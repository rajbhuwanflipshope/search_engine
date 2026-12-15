"""
Resumable bulk-updater that adds rating, rating_count, and price_graph data-density
popularity to existing OpenSearch products-v1 documents without deleting the index.
"""
import json
import sys
import time
from datetime import date
from pathlib import Path

from bson import ObjectId
from opensearchpy import helpers

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from Search.config import OPENSEARCH_INDEX, TARGET_STORE_IDS, get_mongo_collection, get_opensearch_client
from Search.popularity_utils import compute_data_popularity

CHECKPOINT_FILE = BASE_DIR / "popularity_checkpoint.json"
BATCH_SIZE = 2000
FRESH = "--fresh" in sys.argv


def ensure_mapping(os_client):
    """Adds rating, rating_count, and popularity fields to products-v1 if missing."""
    os_client.indices.put_mapping(
        index=OPENSEARCH_INDEX,
        body={
            "properties": {
                "rating": {"type": "float"},
                "rating_count": {"type": "integer"},
                "popularity": {"type": "float"},
            }
        },
    )
    print(f"Updated mapping on '{OPENSEARCH_INDEX}' with rating, rating_count, popularity.")


def load_checkpoint():
    if FRESH and CHECKPOINT_FILE.exists():
        CHECKPOINT_FILE.unlink()
    if CHECKPOINT_FILE.exists():
        try:
            data = json.loads(CHECKPOINT_FILE.read_text(encoding="utf-8"))
            return data.get("last_id"), int(data.get("updated", 0))
        except Exception:
            pass
    return None, 0


def save_checkpoint(last_id: str, updated: int):
    CHECKPOINT_FILE.write_text(
        json.dumps({"last_id": last_id, "updated": updated}),
        encoding="utf-8",
    )


def _safe_float(val):
    try:
        v = float(val)
        return v if v > 0 else 0.0
    except (TypeError, ValueError):
        return 0.0


def _safe_int(val):
    try:
        v = int(float(val))
        return v if v > 0 else 0
    except (TypeError, ValueError):
        return 0


def main():
    os_client = get_opensearch_client(timeout=60)
    ensure_mapping(os_client)

    col = get_mongo_collection(timeout_ms=10000)
    db = col.database

    # Preload rating/rating_count from site_deals (168k) and product_specifications (15k)
    print("Loading ratings from site_deals and product_specifications...")
    extra_ratings = {}
    for sd in db["site_deals"].find({}, {"sid": 1, "pid": 1, "rating": 1, "rating_count": 1}):
        r = _safe_float(sd.get("rating"))
        rc = _safe_int(sd.get("rating_count"))
        if r > 0 or rc > 0:
            try:
                extra_ratings[(int(sd["sid"]), str(sd["pid"]))] = (r, rc)
            except (TypeError, ValueError):
                pass
    for ps in db["product_specifications"].find({}, {"sid": 1, "pid": 1, "rating": 1, "rating_count": 1}):
        try:
            k = (int(ps["sid"]), str(ps["pid"]))
        except (TypeError, ValueError):
            continue
        if k not in extra_ratings:
            r = _safe_float(ps.get("rating"))
            rc = _safe_int(ps.get("rating_count"))
            if r > 0 or rc > 0:
                extra_ratings[k] = (r, rc)
    print(f"Loaded {len(extra_ratings):,} supplemental ratings.")

    last_id, total_updated = load_checkpoint()
    query = {"sid": {"$in": TARGET_STORE_IDS}}
    if last_id:
        query["_id"] = {"$gt": ObjectId(last_id)}
        print(f"Resuming from _id > {last_id} (already updated {total_updated:,})")

    today = date.today()
    start_time = time.time()
    cursor = col.find(
        query,
        {"_id": 1, "sid": 1, "pid": 1, "rating": 1, "rating_count": 1, "data": 1},
        batch_size=BATCH_SIZE,
    ).sort("_id", 1)

    actions = []
    latest_oid = last_id
    for doc in cursor:
        oid_str = str(doc["_id"])
        latest_oid = oid_str
        pop = compute_data_popularity(doc.get("data"), today=today)
        r = _safe_float(doc.get("rating"))
        rc = _safe_int(doc.get("rating_count"))

        if r == 0.0 and rc == 0 and doc.get("sid") is not None and doc.get("pid"):
            try:
                ext = extra_ratings.get((int(doc["sid"]), str(doc["pid"])))
                if ext:
                    r, rc = ext
            except (TypeError, ValueError):
                pass

        # Always write the values, so products whose popularity fell to 0 are refreshed too.
        actions.append({
            "_op_type": "update",
            "_index": OPENSEARCH_INDEX,
            "_id": oid_str,
            "doc": {
                "rating": r,
                "rating_count": rc,
                "popularity": pop,
            },
        })

        if len(actions) >= BATCH_SIZE:
            helpers.bulk(os_client, actions, raise_on_error=False, request_timeout=60)
            total_updated += len(actions)
            actions.clear()
            save_checkpoint(latest_oid, total_updated)
            elapsed = max(time.time() - start_time, 1.0)
            print(f"Updated {total_updated:,} docs ({int(total_updated / elapsed):,} docs/sec)", flush=True)

    if actions:
        helpers.bulk(os_client, actions, raise_on_error=False, request_timeout=60)
        total_updated += len(actions)
        save_checkpoint(latest_oid, total_updated)

    if CHECKPOINT_FILE.exists():
        CHECKPOINT_FILE.unlink()  # finished: the next run recomputes every product
    print(f"Done! Total updated: {total_updated:,}", flush=True)


if __name__ == "__main__":
    main()

