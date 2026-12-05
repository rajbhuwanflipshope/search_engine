# Flipshope Search Engine - Production API

Standalone, high-performance e-commerce search and real-time product indexing API powered by **OpenSearch**.

---

## 1. Directory Structure

This `Search/` folder is completely standalone and contains everything needed to run the API:

```text
Search/
├── .env                    # Production environment configuration & API keys
├── requirements.txt        # Minimal production Python dependencies (no Streamlit)
├── __init__.py             # Package exports & sys.path configuration
├── api.py                  # FastAPI route handlers (/search, /index/products, /health)
├── search_service.py       # API orchestration, store filtering, & fast ID extraction
├── search_engine.py        # Core OpenSearch ranking, scoring & candidate selection
├── query_builder.py        # OpenSearch bool boosting query DSL builder
├── nlp_utils.py            # Tokenization, cleaning, demographic parsing, & spellcheck
├── taxonomy_learner.py     # Dynamic catalog vocabulary learner
└── schemas.py              # Pydantic request & response models
```

---

## 2. API Key Authentication

Set in `.env`:
```ini
REQUIRE_API_KEY=true
SEARCH_API_KEYS=fs_live_sec_prod_key_982347,fs_prod_live_2761afaa13c31d4900f9577545720e5c1966d0d20b26a35c
```

### Passing the API Key in Client Requests

Clients can authenticate using either:

1. **Header (Recommended)**:
   ```bash
   curl -H "X-API-Key: fs_live_sec_prod_key_982347" "http://YOUR_SERVER_IP:8000/search?q=ac"
   ```

2. **Query Parameter**:
   ```bash
   curl "http://YOUR_SERVER_IP:8000/search?q=ac&api_key=fs_live_sec_prod_key_982347"
   ```

*Note: The `/health` endpoint is unauthenticated so load balancers, Docker, and Kubernetes health probes can check status freely.*

---

## 3. Server Setup & Startup

### Step A: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step B: Run the Server

* **Single Worker (Development / Small VM)**:
  ```bash
  uvicorn api:app --host 0.0.0.0 --port 8000
  ```

* **Multi-Worker Production (High Concurrency)**:
  ```bash
  uvicorn api:app --host 0.0.0.0 --port 8000 --workers 4
  ```

### Step C: Verify Endpoints
* **API Documentation**: `http://YOUR_SERVER_IP:8000/docs`
* **Health Check**: `http://YOUR_SERVER_IP:8000/health`
* **Search Endpoint**: `http://YOUR_SERVER_IP:8000/search?q=iphone+15`
* **Indexing Endpoint**: `http://YOUR_SERVER_IP:8000/index/products`

### Step D: Search Response Format
The search API returns matching product `_id` strings (which callers can use for lightweight, zero-latency hydration):
```json
{
  "query": "iphone 15",
  "total_matches": 20,
  "results": [
    "668fa61b382b50091159bb5b",
    "67c141874de507eeef1d47f6",
    "668fa61b382b50091159bb5d"
  ]
}
```

---

## 4. Live Data Indexing & Ingestion API

You can push newly scraped or updated products directly into OpenSearch `products-v1` in real time.

### A. Index a Single Product (or Array of Products)

* **Endpoint**: `POST /index/products?refresh=true`
* **Headers**: `X-API-Key: fs_live_sec_prod_key_982347`, `Content-Type: application/json`
* **Body** (Single product or JSON array up to 1000 items):
```json
{
  "product_id": "flipkart_MOB12345",
  "title": "Samsung Galaxy S24 Ultra 5G 256GB Titanium Gray",
  "category": "1",
  "sub_cat_id": "101",
  "price": 129999.0,
  "brand": "Samsung",
  "sid": 1
}
```

```bash
curl -X POST "http://YOUR_SERVER_IP:8000/index/products?refresh=true" \
  -H "X-API-Key: fs_live_sec_prod_key_982347" \
  -H "Content-Type: application/json" \
  -d '{
    "product_id": "flipkart_MOB12345",
    "title": "Samsung Galaxy S24 Ultra 5G 256GB Titanium Gray",
    "category": "1",
    "sub_cat_id": "101",
    "price": 129999.0,
    "brand": "Samsung",
    "sid": 1
  }'
```

* **Batch Ingestion (Array)**:
```bash
curl -X POST "http://YOUR_SERVER_IP:8000/index/products?refresh=false" \
  -H "X-API-Key: fs_live_sec_prod_key_982347" \
  -H "Content-Type: application/json" \
  -d '[
    {"product_id": "p1", "title": "Product One", "sub_cat_id": "101", "price": 1999.0, "sid": 1},
    {"product_id": "p2", "title": "Product Two", "sub_cat_id": "101", "price": 2999.0, "sid": 2}
  ]'
```

### B. Delete a Product from Index

* **Endpoint**: `DELETE /index/products/{product_id}?refresh=true`
* **Headers**: `X-API-Key: fs_live_sec_prod_key_982347`

```bash
curl -X DELETE "http://YOUR_SERVER_IP:8000/index/products/flipkart_MOB12345?refresh=true" \
  -H "X-API-Key: fs_live_sec_prod_key_982347"
```

