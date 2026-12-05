import asyncio
import os
import sys

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from app import app
from routes.search import SearchRequest, health, search_products


async def run_tests():
    print("Running Search API Tests...")
    paths = set(app.openapi().get("paths", {}).keys())
    assert "/search" in paths, f"Missing /search route in {paths}"
    assert "/health" in paths, f"Missing /health route in {paths}"

    # 1. Health check
    h_res = health()
    assert h_res == {"status": "ok"}, f"Unexpected health payload: {h_res}"
    print(" [PASS] GET /health passed.")

    # 2. Search endpoint (exact sim_project schema: job_id + title -> job_id + similar_products)
    data = await search_products(SearchRequest(job_id="test-job-001", title="puma ballets"))
    assert set(data.keys()) == {"job_id", "similar_products"}, f"Unexpected keys: {data.keys()}"
    assert data.get("job_id") == "test-job-001", f"Unexpected job_id: {data}"
    prods = data.get("similar_products", [])
    assert isinstance(prods, list) and len(prods) > 0, f"Expected similar_products, got: {data}"
    assert set(prods[0].keys()) == {"_id", "score"}, f"Unexpected item keys: {prods[0].keys()}"
    print(f" [PASS] POST /search (title) passed ({len(prods)} similar_products, first={prods[0]}).")

    # 3. Search endpoint with query field alias
    data_q = await search_products(SearchRequest(job_id="test-job-002", query="v neck sweater"))
    assert set(data_q.keys()) == {"job_id", "similar_products"}
    assert len(data_q["similar_products"]) > 0
    print(f" [PASS] POST /search (query) passed ({len(data_q['similar_products'])} similar_products).")

    # 4. Empty title
    res_empty = await search_products(SearchRequest(job_id="test-job-003", title=""))
    assert res_empty == {"job_id": "test-job-003", "similar_products": []}
    print(" [PASS] POST /search empty title passed.")

    print("\nAll Search API tests passed successfully!")


if __name__ == "__main__":
    asyncio.run(run_tests())
