"""
Search API Package
Contains FastAPI route handlers, schemas, and search service.
"""
import os
import sys

# Ensure Search directory and search_en (parent directory) are in sys.path
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(CURRENT_DIR)
for _p in [CURRENT_DIR, PARENT_DIR]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from .schemas import SearchResponse, HealthResponse
from .search_service import SearchService


