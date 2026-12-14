import os
import sys
import uvicorn

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

if __name__ == "__main__":
    host = os.getenv("SEARCH_API_HOST", "0.0.0.0")
    port = int(os.getenv("SEARCH_API_PORT", "8001"))
    workers = max(1, int(os.getenv("SEARCH_API_WORKERS", "2")))
    uvicorn.run("app:app", host=host, port=port, workers=workers, reload=False, log_level="info")

