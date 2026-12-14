import math
import os
import sys
import time
from pathlib import Path
from opensearchpy import OpenSearch, helpers
from pymongo import MongoClient
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")
load_dotenv()

# Database Config
MONGO_URI = os.getenv("MONGO_URI") or os.getenv("MONGODB_URI")
if not MONGO_URI:
    raise SystemExit("MONGO_URI is not set. Add it to search_api/.env (see .env.example).")
OPENSEARCH_HOST = os.getenv("OPENSEARCH_HOST", "localhost")
OPENSEARCH_PORT = int(os.getenv("OPENSEARCH_PORT", "9200"))
INDEX_NAME = os.getenv("OPENSEARCH_INDEX", "products-v1")
BATCH_SIZE = 1000

TARGET_STORE_IDS = [1, 2, 5, 6, 7, 9, 10, 13, 14, 15]


def create_index_if_not_exists(os_client):
    """Ensures BM25 index mapping is configured in OpenSearch."""
    if os_client.indices.exists(index=INDEX_NAME):
        print(f"OpenSearch index '{INDEX_NAME}' already exists.")
        return
    mapping = {
        "settings": {
            "number_of_shards": 3,
            "number_of_replicas": 0,
            "refresh_interval": "-1",  # Maximum bulk indexing throughput
            "index.similarity.default": {"type": "BM25", "b": 0.85, "k1": 1.2},
        },
        "mappings": {
            "properties": {
                "product_id": {"type": "keyword"},
                "title": {"type": "text", "fields": {"raw": {"type": "keyword", "ignore_above": 512}}},
                "brand": {"type": "text", "fields": {"raw": {"type": "keyword"}}},
                "category": {"type": "text", "fields": {"raw": {"type": "keyword"}}},
                "sub_cat_id": {"type": "keyword"},
                "category_name": {"type": "text", "fields": {"raw": {"type": "keyword"}}},
                "subcategory_name": {"type": "text", "fields": {"raw": {"type": "keyword"}}},
                "price": {"type": "float"},
                "sid": {"type": "keyword"},
                "rating": {"type": "float"},
                "rating_count": {"type": "integer"},
                "popularity": {"type": "float"},
            }
        },
    }
    os_client.indices.create(index=INDEX_NAME, body=mapping)
    print(f"Created OpenSearch index '{INDEX_NAME}'.")


def stream_mongo_documents(mongo_col, taxonomy):
    """Generates bulk action payloads directly from MongoDB."""
    cursor = mongo_col.find(
        {
            "title": {"$exists": True, "$ne": None},
            "category": {"$exists": True, "$ne": None},
            "sub_cat_id": {"$exists": True, "$ne": None},
            "price": {"$exists": True, "$ne": None},
            "pid": {"$exists": True, "$ne": None},
            "sid": {"$in": TARGET_STORE_IDS},
        },
        projection={"_id": 1, "pid": 1, "title": 1, "category": 1, "sub_cat_id": 1, "brand": 1, "price": 1, "sid": 1},
        batch_size=BATCH_SIZE,
    )

    for doc in cursor:
        pid = str(doc["_id"]).strip()
        sub_cat_id = str(doc.get("sub_cat_id", "")).strip()
        tax = taxonomy.get(sub_cat_id, {})

        raw_price = doc.get("price")
        price_val = None
        if raw_price is not None:
            try:
                v = float(raw_price)
                if math.isfinite(v):
                    price_val = v
            except (ValueError, TypeError):
                pass

        if price_val is None:
            continue

        yield {
            "_op_type": "index",
            "_index": INDEX_NAME,
            "_id": pid,
            "_source": {
                "product_id": pid,
                "pid": str(doc.get("pid", "")).strip() or None,
                "title": str(doc.get("title", "")).strip(),
                "brand": str(doc.get("brand", "")).strip() or None,
                "category": str(doc.get("category", "")).strip(),
                "sub_cat_id": sub_cat_id,
                "category_name": tax.get("cat_name"),
                "subcategory_name": tax.get("sub_cat_name"),
                "price": price_val,
                "sid": str(doc.get("sid", "")).strip(),
            },
        }


def run_sync():
    os_client = OpenSearch([{"host": OPENSEARCH_HOST, "port": OPENSEARCH_PORT}], timeout=60)
    create_index_if_not_exists(os_client)

    mclient = MongoClient(MONGO_URI)
    db = mclient["fs_graph"]

    taxonomy = {}
    for c in db["store_deals_category"].find():
        sid = str(c.get("sub_cat_id", ""))
        if sid:
            taxonomy[sid] = {"sub_cat_name": c.get("sub_cat_name"), "cat_name": c.get("cat_name")}

    print(f"Loaded {len(taxonomy)} categories. Streaming products from MongoDB into OpenSearch...")
    start_time = time.time()
    total = 0

    for ok, result in helpers.streaming_bulk(
        os_client, stream_mongo_documents(db["price_graph"], taxonomy), chunk_size=BATCH_SIZE, max_retries=5, raise_on_error=False
    ):
        if ok:
            total += 1
            if total % 50000 == 0:
                elapsed = time.time() - start_time
                print(f"Indexed {total:,} products ({int(total/elapsed):,} docs/sec)")

    os_client.indices.put_settings(index=INDEX_NAME, body={"index": {"refresh_interval": "1s"}})
    print(f"Sync complete! Total {total:,} products indexed in {round((time.time()-start_time)/60, 1)} minutes.")


if __name__ == "__main__":
    run_sync()

