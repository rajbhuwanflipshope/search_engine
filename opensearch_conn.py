import os
import sys
from dotenv import load_dotenv

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_SEARCH_DIR = os.path.join(CURRENT_DIR, "Search")
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)

for p in (LOCAL_SEARCH_DIR, CURRENT_DIR):
    if os.path.isdir(p) and p not in sys.path:
        sys.path.insert(0, p)
if os.path.isdir(PROJECT_ROOT) and PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

# Prefer bundled search_api/.env or search_api/Search/.env
for env_path in (os.path.join(CURRENT_DIR, ".env"), os.path.join(LOCAL_SEARCH_DIR, ".env")):
    if os.path.isfile(env_path):
        load_dotenv(env_path)
load_dotenv()

from Search.search_service import SearchService

_search_service = None


def get_search_service() -> SearchService:
    global _search_service
    if _search_service is None:
        _search_service = SearchService()
        print("search_ready")
    return _search_service
