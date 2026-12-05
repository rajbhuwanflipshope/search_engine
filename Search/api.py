import logging
import os
import sys
from typing import Optional, List, Union

# Ensure parent directory (search_en) and package directory (Search) are on sys.path
PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
for _p in [CURRENT_DIR, PARENT_DIR]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fastapi import FastAPI, Query, HTTPException, Security, status, Depends, Body
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader, APIKeyQuery

try:
    from .schemas import (
        SearchResponse,
        SearchRequest,
        ProductSearchResult,
        HealthResponse,
        ProductIngestItem,
        IndexResponse,
        DeleteProductResponse,
    )
    from .search_service import SearchService
except ImportError:
    from schemas import (
        SearchResponse,
        SearchRequest,
        ProductSearchResult,
        HealthResponse,
        ProductIngestItem,
        IndexResponse,
        DeleteProductResponse,
    )
    from search_service import SearchService

from config import API_KEYS, API_KEY_HEADER_NAME, REQUIRE_API_KEY

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("search_api")

# ---------------- FastAPI App Initialization ----------------
app = FastAPI(
    title="Flipshope Search Engine API",
    description="Fast e-commerce search returning product _ids and real-time product indexing API powered by OpenSearch.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

# Enable Cross-Origin Resource Sharing (CORS)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)

# ---------------- API Key Authentication ----------------
header_scheme = APIKeyHeader(name=API_KEY_HEADER_NAME, auto_error=False)
query_scheme = APIKeyQuery(name="api_key", auto_error=False)


def verify_api_key(
    header_key: Optional[str] = Security(header_scheme),
    query_key: Optional[str] = Security(query_scheme),
) -> str:
    """Validates API Key from header 'X-API-Key' or URL parameter '?api_key='."""
    if not REQUIRE_API_KEY:
        return "development"

    key = header_key or query_key
    if not key or key not in API_KEYS:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={
                "error": "unauthorized",
                "message": f"Invalid or missing API key. Provide a valid key via '{API_KEY_HEADER_NAME}' header or '?api_key=' query parameter.",
            },
            headers={"WWW-Authenticate": "ApiKey"},
        )
    return key


# ---------------- API Endpoints ----------------

@app.get("/", summary="API Root", tags=["General"])
def root():
    """Service status and available endpoints."""
    return {
        "service": "Flipshope Search Engine API",
        "status": "online",
        "version": "1.0.0",
        "documentation": "/docs",
        "endpoints": {
            "search": "GET /search?q={query}&api_key={key}",
            "index_products": "POST /index/products (Body: ProductIngestItem or Array)",
            "delete_product": "DELETE /index/products/{product_id}",
            "health": "GET /health",
        },
    }


@app.get("/health", response_model=HealthResponse, summary="Health Check", tags=["System"])
def health():
    """Checks live connectivity to OpenSearch and MongoDB."""
    service = SearchService.get_instance()
    os_ok = False
    try:
        os_ok = service.os_client.ping()
    except Exception:
        pass

    mongo_ok = False
    try:
        if service.mongo_col is not None:
            service.mongo_col.database.command("ping")
            mongo_ok = True
    except Exception:
        pass

    return HealthResponse(
        status="healthy" if (os_ok and mongo_ok) else "degraded",
        opensearch="healthy" if os_ok else "unreachable",
        mongodb="healthy" if mongo_ok else "unreachable",
    )


@app.get("/search", response_model=SearchResponse, summary="Search Products (GET)", tags=["Search"])
def search_products_get(
    q: str = Query(..., description="Search query string (e.g. 'samsung galaxy s23', 'safari bags')"),
    page: int = Query(1, ge=1, description="Page number"),
    limit: int = Query(20, ge=1, le=100, description="Items per page"),
    sort_by: Optional[str] = Query(None, description="'relevance', 'Price: Low to High', 'Price: High to Low'"),
    store_ids: Optional[str] = Query(None, description="Comma-separated store IDs (e.g. '1,2,13')"),
    include_products: bool = Query(False, description="Whether to include full product objects (title, price, image, etc.)"),
    min_price: Optional[float] = Query(None, description="Minimum price filter in INR"),
    max_price: Optional[float] = Query(None, description="Maximum price filter in INR"),
    _api_key: str = Depends(verify_api_key),
):
    """
    Search products across target stores with:
    - Typo autocorrection
    - Intent classification (hardware vs accessory)
    - Strict 10-store restriction (Flipkart, Amazon, Croma, Myntra, Ajio, Meesho, etc.)
    - Returns matching product _id strings and optionally full product details.
    """
    parsed_sids = None
    if store_ids:
        try:
            parsed_sids = [int(s.strip()) for s in store_ids.split(",") if s.strip()]
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid store_ids format. Must be integers like '1,2,13'.")

    service = SearchService.get_instance()
    return service.search(
        query=q,
        page=page,
        limit=limit,
        sort_by=sort_by,
        min_price=min_price,
        max_price=max_price,
        store_ids=parsed_sids,
        include_products=include_products,
    )


@app.post("/search", response_model=SearchResponse, summary="Search Products (POST)", tags=["Search"])
def search_products_post(
    req: SearchRequest = Body(
        ...,
        examples={
            "simple": {
                "summary": "Basic Search Example",
                "value": {
                    "query": "samsung galaxy s23",
                    "limit": 10,
                    "include_products": True
                }
            }
        }
    ),
    _api_key: str = Depends(verify_api_key),
):
    """
    POST Search API accepting a JSON payload for advanced querying.
    Supports price boundaries, store filtering, and full product objects.
    """
    service = SearchService.get_instance()
    return service.search(
        query=req.query,
        page=req.page,
        limit=req.limit,
        sort_by=req.sort_by,
        min_price=req.min_price,
        max_price=req.max_price,
        store_ids=req.store_ids,
        include_products=req.include_products,
    )


@app.post("/index/products", response_model=IndexResponse, summary="Index Live Products", tags=["Indexing"])
def index_products(
    payload: Union[ProductIngestItem, List[ProductIngestItem]] = Body(
        ...,
        description="Single product or array of products to index into OpenSearch products-v1",
        examples={
            "single": {
                "summary": "Single Product Example",
                "value": {
                    "product_id": "test_live_prod_101",
                    "title": "OnePlus 13 Pro 5G 256GB Black",
                    "category": "1",
                    "sub_cat_id": "101",
                    "price": 64999.0,
                    "brand": "OnePlus",
                    "sid": 1
                }
            }
        }
    ),
    refresh: bool = Query(True, description="Make searchable immediately. Set False for large bulk batches."),
    _api_key: str = Depends(verify_api_key),
):
    """
    Live Product Indexing API:
    - Accepts a single product object OR a JSON array of up to 1000 products.
    - Idempotent: If product_id exists, updates/replaces; if new, inserts.
    - Auto-enriches category & subcategory display names from dynamic taxonomy when sub_cat_id is provided.
    - Requires valid API Key (`X-API-Key` or `?api_key=`).
    """
    items = [payload] if isinstance(payload, ProductIngestItem) else payload
    service = SearchService.get_instance()
    return service.index_products(items=items, refresh=refresh)


@app.delete("/index/products/{product_id}", response_model=DeleteProductResponse, summary="Delete Product from Index", tags=["Indexing"])
def delete_product(
    product_id: str,
    refresh: bool = Query(True, description="Immediately remove from search index"),
    _api_key: str = Depends(verify_api_key),
):
    """
    Deletes a product from OpenSearch products-v1 by product_id.
    - Idempotent: Returns success even if product was already absent.
    - Requires valid API Key (`X-API-Key` or `?api_key=`).
    """
    service = SearchService.get_instance()
    return service.delete_product(product_id=product_id, refresh=refresh)


# ---------------- Local Dev Runner ----------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
