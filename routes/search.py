import asyncio
import logging
import os
import threading
import time
from collections import OrderedDict

from typing import Optional

from fastapi import APIRouter, HTTPException
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel

from opensearch_conn import get_search_service
from warmup import record as record_search  # Search/ is on the path after opensearch_conn

logger = logging.getLogger("search_api")

router = APIRouter()

# -------------------------
# Config
# -------------------------

TOP_K = 100
RESULT_CACHE_TTL_SECONDS = max(0, int(os.getenv("SEARCH_RESULT_CACHE_TTL_SECONDS", "300")))
RESULT_CACHE_MAX_SIZE = max(1, int(os.getenv("SEARCH_RESULT_CACHE_MAX_SIZE", "5000")))
MAX_ACTIVE_SEARCHES = max(1, int(os.getenv("SEARCH_MAX_ACTIVE", "8")))
MAX_QUEUED_SEARCHES = max(0, int(os.getenv("SEARCH_MAX_QUEUED", "32")))

# Bound admitted work per worker: active searches plus a finite waiting queue.
_request_admission = asyncio.Semaphore(MAX_ACTIVE_SEARCHES + MAX_QUEUED_SEARCHES)
_active_searches = asyncio.Semaphore(MAX_ACTIVE_SEARCHES)
_result_cache = OrderedDict()
_result_cache_lock = threading.Lock()
# Searches running right now in this worker, by normalized text. A request for the same text
# waits for that search instead of starting another one (only touched on the event loop thread).
_in_flight: dict = {}


# -------------------------
# Init
# -------------------------

search_service = get_search_service()


# -------------------------
# Schema
# -------------------------

class SearchRequest(BaseModel):
    job_id: str
    title: Optional[str] = None
    query: Optional[str] = None
    search_query: Optional[str] = None

    def get_search_text(self) -> str:
        return (self.title or self.query or self.search_query or "").strip()


# -------------------------
# Core Search
# -------------------------

async def find_similar_products(title: str):
    if not title or not title.strip():
        return []

    normalized_title = " ".join(title.casefold().split())
    record_search(normalized_title)  # popular searches are what the warm-up runs
    now = time.monotonic()
    if RESULT_CACHE_TTL_SECONDS:
        with _result_cache_lock:
            cached = _result_cache.get(normalized_title)
            if cached is not None:
                expires_at, products = cached
                if expires_at > now:
                    _result_cache.move_to_end(normalized_title)
                    return [dict(product) for product in products]
                _result_cache.pop(normalized_title, None)

    running = _in_flight.get(normalized_title)
    if running is not None:
        products = await asyncio.shield(running)
        return [dict(product) for product in products]

    # Reject excess load rather than allowing an unbounded number of requests to wait.
    if _request_admission.locked():
        raise HTTPException(status_code=503, detail="Search is busy; retry shortly.")

    await _request_admission.acquire()
    shared = asyncio.get_running_loop().create_future()
    _in_flight[normalized_title] = shared
    try:
        async with _active_searches:
            res = await run_in_threadpool(
                search_service.search,
                query=title.strip(),
                limit=TOP_K,
                include_products=True,
                fetch_mongo_details=False,
            )

        products = [
            {
                "_id": str(p.product_id),
                "score": round(float(p.score or 0.0), 4),
            }
            for p in (res.products or [])
            if p.product_id
        ]
        if RESULT_CACHE_TTL_SECONDS:
            with _result_cache_lock:
                _result_cache[normalized_title] = (time.monotonic() + RESULT_CACHE_TTL_SECONDS, products)
                _result_cache.move_to_end(normalized_title)
                while len(_result_cache) > RESULT_CACHE_MAX_SIZE:
                    _result_cache.popitem(last=False)
        shared.set_result(products)
        return [dict(product) for product in products]

    except BaseException as exc:
        if isinstance(exc, Exception):
            logger.exception("Search failed")
        if not shared.done():
            shared.set_exception(exc if isinstance(exc, Exception) else RuntimeError("search cancelled"))
            shared.exception()  # mark as seen, so asyncio does not warn when nobody was waiting
        raise
    finally:
        _request_admission.release()
        if _in_flight.get(normalized_title) is shared:
            del _in_flight[normalized_title]


# -------------------------
# Routes
# -------------------------

@router.post("/search")
async def search_products(request: SearchRequest):
    try:
        route_started = time.perf_counter()
        search_text = request.get_search_text()
        logger.info(f"job_id {request.job_id} query {search_text}")
        similar_products = await find_similar_products(search_text)
        logger.info(
            "search_request_timing job_id=%s elapsed_ms=%.1f result_count=%d",
            request.job_id,
            (time.perf_counter() - route_started) * 1000,
            len(similar_products),
        )
        return {
            "job_id": request.job_id,
            "similar_products": similar_products,
        }

    except HTTPException:
        raise
    except Exception:
        # Details are in the log (find_similar_products); don't send internal errors to callers.
        raise HTTPException(status_code=500, detail="Search failed")


@router.get("/health")
def health():
    return {"status": "ok"}

