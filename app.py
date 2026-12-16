import logging
import os
import sys

from fastapi import FastAPI

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logging.getLogger("opensearch").setLevel(logging.WARNING)

from routes.search import TOP_K, router as search_router, search_service
from index_maintenance import start_daily_merge  # Search/ is on the path after routes.search
from warmup import run_warmup, run_warmup_in_background, start_recording

app = FastAPI(title="Search API")

app.include_router(search_router)


def _warm_search(text: str):
    # The same call the /search route makes, without its result cache.
    search_service.search(query=text, limit=TOP_K, include_products=True, fetch_mongo_details=False)


@app.on_event("startup")
def _schedule_maintenance():
    # Popular searches are counted and saved, so a warm-up knows what to run.
    start_recording()
    # Daily index merge at INDEX_MERGE_AT (India time); one worker runs it, the others skip.
    # After a merge that changed the index, that worker runs the warm-up.
    start_daily_merge(after_merge=lambda: run_warmup(_warm_search, "after index merge", one_worker=False))
    # Warm-up after the API starts (one worker; the other skips). Delayed so startup finishes first.
    run_warmup_in_background(_warm_search, "API start", delay_seconds=20)

