import logging

from typing import Optional

from fastapi import APIRouter, HTTPException
from starlette.concurrency import run_in_threadpool
from pydantic import BaseModel

from opensearch_conn import get_search_service

logger = logging.getLogger("search_api")

router = APIRouter()

# -------------------------
# Config
# -------------------------

TOP_K = 100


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

    try:
        res = await run_in_threadpool(
            search_service.search,
            query=title.strip(),
            limit=TOP_K,
            include_products=True,
            fetch_mongo_details=False,
        )

        return [
            {
                "_id": str(p.product_id),
                "score": round(float(p.score or 0.0), 4),
            }
            for p in (res.products or [])
            if p.product_id
        ]

    except Exception as e:
        print("SEARCH ERROR:", str(e))
        raise e


# -------------------------
# Routes
# -------------------------

@router.post("/search")
async def search_products(request: SearchRequest):
    try:
        search_text = request.get_search_text()
        logger.info(f"job_id {request.job_id} query {search_text}")
        similar_products = await find_similar_products(search_text)
        return {
            "job_id": request.job_id,
            "similar_products": similar_products,
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e),
        )


@router.get("/health")
def health():
    return {"status": "ok"}

