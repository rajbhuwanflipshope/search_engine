import logging
import os
import sys

from fastapi import FastAPI

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logging.getLogger("opensearch").setLevel(logging.WARNING)

from routes.search import router as search_router
from index_maintenance import start_daily_merge  # Search/ is on the path after routes.search

app = FastAPI(title="Search API")

app.include_router(search_router)


@app.on_event("startup")
def _schedule_maintenance():
    # Daily index merge at INDEX_MERGE_AT (India time); one worker runs it, the others skip.
    start_daily_merge()

