"""
Parallel Mongo -> OpenSearch sync, one pass for everything.

Reads products from fs_graph.price_graph and writes them, with rating, rating_count and
popularity, into an OpenSearch index. The products are split into _id ranges and worker
processes sync the ranges in parallel. Each range keeps its own checkpoint, so a stopped or
crashed run resumes where every range left off.

  # build a new index (created with the current mapping if it does not exist)
  python -u data_pipeline/sync_mongo_to_opensearch.py --index products-v2 --workers 6

  # resume after Ctrl+C or a crash: run the same command again
  # start over, discarding the saved progress
  python -u data_pipeline/sync_mongo_to_opensearch.py --index products-v2 --fresh

Each product is written whole (index op), so the document always matches Mongo exactly.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import shutil
import sys
import time
from datetime import date, datetime, timezone
from pathlib import Path

from bson import ObjectId
from dotenv import load_dotenv
from opensearchpy import OpenSearch, helpers
from pymongo import MongoClient

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
load_dotenv(BASE_DIR / ".env")
load_dotenv()
# Some servers keep their settings only in Search/.env (the file the API reads); root .env still wins.
load_dotenv(BASE_DIR / "Search" / ".env")

from Search.popularity_utils import compute_data_popularity  # noqa: E402

MONGO_URI = os.getenv("MONGO_URI") or os.getenv("MONGODB_URI")
MONGO_DB = os.getenv("MONGO_DB", "fs_graph")
OPENSEARCH_HOST = os.getenv("OPENSEARCH_HOST", "localhost")
OPENSEARCH_PORT = int(os.getenv("OPENSEARCH_PORT", "9200"))
DEFAULT_INDEX = os.getenv("OPENSEARCH_INDEX", "products-v1")
BATCH_SIZE = 1000
CHECKPOINT_EVERY = 10000
STATE_ROOT = BASE_DIR / "sync_state"
LOG_DIR = BASE_DIR / "logs"

TARGET_STORE_IDS = [1, 2, 5, 6, 7, 9, 10, 13, 14, 15]

# Only fields search uses. product_id is the document _id; category names are looked up
# from sub_cat_id in Search/taxonomy_learner.py, so neither is stored.
INDEX_BODY = {
    "settings": {
        "number_of_shards": 3,
        "number_of_replicas": 0,
        "refresh_interval": "-1",  # off while building; set to 1s at the end
        "index.similarity.default": {"type": "BM25", "b": 0.85, "k1": 1.2},
    },
    "mappings": {
        "dynamic": "strict",
        "properties": {
            "title": {"type": "text", "fields": {"raw": {"type": "keyword", "ignore_above": 512}}},
            "brand": {"type": "text", "fields": {"raw": {"type": "keyword"}}},
            "category": {"type": "text", "fields": {"raw": {"type": "keyword"}}},
            "sub_cat_id": {"type": "keyword"},
            "price": {"type": "float"},
            "sid": {"type": "keyword"},
            "pid": {"type": "keyword"},
            "rating": {"type": "float"},
            "rating_count": {"type": "integer"},
            "popularity": {"type": "float"},
            "synced_at": {"type": "date"},
        },
    },
}


# ---------------------------------------------------------------- small helpers

def os_client():
    return OpenSearch([{"host": OPENSEARCH_HOST, "port": OPENSEARCH_PORT}], timeout=120)


def write_json(path: Path, data: dict):
    """Atomic save. On Windows the swap fails if another program (antivirus, search indexer,
    an editor) has the file open for a moment, so retry, and never crash the sync over it."""
    tmp = path.with_suffix(".tmp")
    payload = json.dumps(data)
    for attempt in range(10):
        try:
            tmp.write_text(payload, encoding="utf-8")
            os.replace(tmp, path)
            return True
        except OSError:
            time.sleep(0.2 * (attempt + 1))
    print(f"WARNING: could not save {path.name} (file locked); will retry at the next save.", flush=True)
    return False


def read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def norm_id(val) -> str:
    """Mongo stores some ids as floats (1401.0); search filters on "1401"."""
    s = str(val if val is not None else "").strip()
    return s[:-2] if s.endswith(".0") else s


def pos_float(val) -> float:
    try:
        v = float(val)
        return v if v > 0 and math.isfinite(v) else 0.0
    except (TypeError, ValueError):
        return 0.0


def pos_int(val) -> int:
    try:
        v = int(float(val))
    except (TypeError, ValueError, OverflowError):
        return 0
    if v > 2_147_483_647:
        # Scraper bug: the count is sometimes written twice ("26210" -> 2621026210).
        s = str(v)
        half = len(s) // 2
        v = int(s[:half]) if len(s) % 2 == 0 and s[:half] == s[half:] else 0
    return v if v > 0 else 0


# ---------------------------------------------------------------- setup (main process)

def load_taxonomy(db) -> set:
    return {norm_id(c.get("sub_cat_id")) for c in db["store_deals_category"].find({}, {"sub_cat_id": 1})} - {""}


def load_extra_ratings(db) -> dict:
    """Ratings kept outside price_graph: site_deals first, then product_specifications."""
    extra = {}
    for coll in ("site_deals", "product_specifications"):
        for d in db[coll].find({}, {"sid": 1, "pid": 1, "rating": 1, "rating_count": 1}):
            try:
                k = (int(d["sid"]), str(d["pid"]))
            except (KeyError, TypeError, ValueError):
                continue
            r, rc = pos_float(d.get("rating")), pos_int(d.get("rating_count"))
            if k not in extra and (r > 0 or rc > 0):
                extra[k] = (r, rc)
    return extra


def plan_ranges(col, n_ranges: int) -> list:
    """Split the collection into roughly equal _id ranges using a random sample of _ids."""
    sample = sorted(d["_id"] for d in col.aggregate(
        [{"$sample": {"size": 20000}}, {"$project": {"_id": 1}}], allowDiskUse=True))
    cuts = sorted({str(sample[int(len(sample) * i / n_ranges)]) for i in range(1, n_ranges)}) if sample else []
    bounds = [None] + cuts + [None]
    return [{"lo": bounds[i], "hi": bounds[i + 1]} for i in range(len(bounds) - 1)]


# ---------------------------------------------------------------- worker

_W = {}


def _init_worker(index, run_started, taxonomy, extra_ratings, state_dir):
    _W.update(index=index, run_started=run_started, taxonomy=taxonomy,
              extra=extra_ratings, state_dir=Path(state_dir))


def _build_doc(doc, today):
    """Returns (action, None) or (None, skip_reason)."""
    title = str(doc.get("title") or "").strip()
    if not title:
        return None, "empty_title"
    sub_cat_id = norm_id(doc.get("sub_cat_id"))
    if sub_cat_id not in _W["taxonomy"]:
        return None, "unknown_category"
    try:
        price = float(doc.get("price"))
        if not math.isfinite(price):
            raise ValueError
    except (TypeError, ValueError):
        return None, "bad_price"

    rating, rating_count = pos_float(doc.get("rating")), pos_int(doc.get("rating_count"))
    if rating > 5:
        rating = 0.0  # scraper bug: some products carry their price in the rating field
    if rating == 0 and rating_count == 0:
        try:
            rating, rating_count = _W["extra"].get((int(doc["sid"]), str(doc["pid"])), (0.0, 0))
        except (KeyError, TypeError, ValueError):
            pass
        if rating > 5:
            rating = 0.0

    return {
        "_op_type": "index",
        "_index": _W["index"],
        "_id": str(doc["_id"]),
        "_source": {
            "title": title,
            "brand": str(doc.get("brand") or "").strip() or None,
            "category": norm_id(doc.get("category")),
            "sub_cat_id": sub_cat_id,
            "price": price,
            "sid": norm_id(doc.get("sid")),
            "pid": str(doc.get("pid") or "").strip() or None,
            "rating": rating,
            "rating_count": rating_count,
            "popularity": compute_data_popularity(doc.get("data"), today=today),
            "synced_at": _W["run_started"],
        },
    }, None


def sync_range(task):
    """Runs one range, retrying from its checkpoint after a network error."""
    for attempt in range(1, 6):
        try:
            return _sync_range_once(task)
        except Exception as e:  # e.g. Mongo connection reset mid-cursor
            print(f"Range {task[0]}: attempt {attempt} failed ({type(e).__name__}: {str(e)[:150]}); retrying.",
                  flush=True)
            time.sleep(10 * attempt)
    return _sync_range_once(task)  # last try: let the error surface


def _sync_range_once(task):
    """Syncs one _id range. Runs in a worker process; resumes from its own checkpoint."""
    rid, rng = task
    state_file = _W["state_dir"] / f"range_{rid:03d}.json"
    st = read_json(state_file) or {"acked_id": None, "ok": 0, "failed": 0, "skipped": {}, "done": False}
    if st.get("done"):
        return rid, st

    query = {
        "title": {"$exists": True, "$ne": None},
        "category": {"$exists": True, "$ne": None},
        "sub_cat_id": {"$exists": True, "$ne": None},
        "price": {"$exists": True, "$ne": None},
        "pid": {"$exists": True, "$ne": None},
        "sid": {"$in": TARGET_STORE_IDS},
    }
    id_cond = {}
    start = st.get("acked_id") or rng["lo"]
    if start:
        id_cond["$gt" if st.get("acked_id") else "$gte"] = ObjectId(start)
    if rng["hi"]:
        id_cond["$lt"] = ObjectId(rng["hi"])
    if id_cond:
        query["_id"] = id_cond

    mclient = MongoClient(MONGO_URI)
    client = os_client()
    col = mclient[MONGO_DB]["price_graph"]
    today = date.today()
    fail_log = open(LOG_DIR / "sync_failed" / f"range_{rid:03d}.jsonl", "a", encoding="utf-8")

    def actions():
        cursor = col.find(query, projection={
            "_id": 1, "pid": 1, "title": 1, "category": 1, "sub_cat_id": 1, "brand": 1, "price": 1,
            "sid": 1, "rating": 1, "rating_count": 1, "data": 1,
        }, batch_size=BATCH_SIZE, no_cursor_timeout=True).sort("_id", 1)
        try:
            for doc in cursor:
                action, skip = _build_doc(doc, today)
                if skip:
                    st["skipped"][skip] = st["skipped"].get(skip, 0) + 1
                else:
                    yield action
        finally:
            cursor.close()

    n = 0
    try:
        for ok, result in helpers.streaming_bulk(
            client, actions(), chunk_size=BATCH_SIZE, max_retries=5,
            raise_on_error=False, raise_on_exception=False, request_timeout=120,
        ):
            item = result.get("index", {}) if isinstance(result, dict) else {}
            if item.get("_id"):
                st["acked_id"] = item["_id"]  # results come back in _id order
            if ok:
                st["ok"] += 1
            else:
                st["failed"] += 1
                err = item.get("error") or result
                fail_log.write(json.dumps({
                    "_id": item.get("_id"),
                    "type": (err.get("type") if isinstance(err, dict) else None) or "unknown",
                    "reason": str(err.get("reason") if isinstance(err, dict) else err)[:500],
                }) + "\n")
            n += 1
            if n % CHECKPOINT_EVERY == 0:
                write_json(state_file, st)
        st["done"] = True
    finally:
        fail_log.close()
        write_json(state_file, st)
        mclient.close()
    return rid, st


# ---------------------------------------------------------------- main

def totals(state_dir: Path, n_ranges: int) -> dict:
    t = {"ok": 0, "failed": 0, "skipped": {}, "done": 0}
    for i in range(n_ranges):
        st = read_json(state_dir / f"range_{i:03d}.json")
        if not st:
            continue
        t["ok"] += st.get("ok", 0)
        t["failed"] += st.get("failed", 0)
        t["done"] += 1 if st.get("done") else 0
        for k, v in (st.get("skipped") or {}).items():
            t["skipped"][k] = t["skipped"].get(k, 0) + v
    return t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", default=DEFAULT_INDEX, help=f"target index (default {DEFAULT_INDEX})")
    ap.add_argument("--workers", type=int, default=6, help="parallel worker processes (default 6)")
    ap.add_argument("--fresh", action="store_true", help="discard saved progress and start over")
    args = ap.parse_args()

    if not MONGO_URI:
        raise SystemExit("MONGO_URI is not set. Add it to search_api/.env (see .env.example).")

    state_dir = STATE_ROOT / args.index
    if args.fresh and state_dir.exists():
        shutil.rmtree(state_dir)
    state_dir.mkdir(parents=True, exist_ok=True)
    (LOG_DIR / "sync_failed").mkdir(parents=True, exist_ok=True)

    client = os_client()
    for attempt in range(40):  # OpenSearch may still be starting (e.g. Docker just restarted)
        try:
            status = client.cluster.health(request_timeout=10).get("status")
            if status in ("yellow", "green"):
                break
            last_error = f"cluster status {status}"
        except Exception as e:
            last_error = f"{type(e).__name__}: {str(e)[:200]}"
        if attempt == 0:
            print(f"Waiting for OpenSearch at {OPENSEARCH_HOST}:{OPENSEARCH_PORT}...", flush=True)
        time.sleep(5)
    else:
        raise SystemExit(f"OpenSearch is not ready ({last_error}). Is the Docker container running?")
    created = False
    if not client.indices.exists(index=args.index):
        client.indices.create(index=args.index, body=INDEX_BODY)
        created = True
        print(f"Created index '{args.index}'.", flush=True)
    else:
        client.indices.put_settings(index=args.index, body={"index": {"refresh_interval": "30s"}})

    mclient = MongoClient(MONGO_URI)
    db = mclient[MONGO_DB]

    run_file = state_dir / "run.json"
    run = read_json(run_file)
    if run:
        print(f"Resuming run started {run['run_started']} ({len(run['ranges'])} ranges).", flush=True)
    else:
        print("Planning ranges...", flush=True)
        run = {
            "index": args.index,
            "run_started": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "ranges": plan_ranges(db["price_graph"], args.workers * 4),
        }
        write_json(run_file, run)

    print("Loading categories and extra ratings...", flush=True)
    taxonomy = load_taxonomy(db)
    extra = load_extra_ratings(db)
    mclient.close()
    print(f"{len(taxonomy)} categories, {len(extra):,} extra ratings. "
          f"Syncing into '{args.index}' with {args.workers} workers...", flush=True)

    n_ranges = len(run["ranges"])
    before = totals(state_dir, n_ranges)["ok"]
    start = time.time()
    tasks = list(enumerate(run["ranges"]))
    with mp.Pool(args.workers, initializer=_init_worker,
                 initargs=(args.index, run["run_started"], taxonomy, extra, str(state_dir))) as pool:
        job = pool.map_async(sync_range, tasks, chunksize=1)
        while not job.ready():
            job.wait(30)
            t = totals(state_dir, n_ranges)
            rate = int((t["ok"] - before) / max(time.time() - start, 1))
            print(f"[{datetime.now():%H:%M:%S}] {t['ok']:,} written, {t['failed']:,} failed, "
                  f"skipped {t['skipped']}, ranges done {t['done']}/{n_ranges} ({rate:,} docs/sec)", flush=True)
        job.get()  # re-raises a worker crash; progress is saved, so rerun the same command to resume

    client.indices.put_settings(index=args.index, body={"index": {"refresh_interval": "1s"}})
    client.indices.refresh(index=args.index)
    t = totals(state_dir, n_ranges)
    count = client.count(index=args.index)["count"]
    shutil.rmtree(state_dir)  # finished: the next run starts from the beginning
    print(f"Sync complete in {round((time.time() - start) / 60, 1)} min: {t['ok']:,} written, "
          f"{t['failed']:,} failed (details in logs/sync_failed/), skipped {t['skipped']}. "
          f"'{args.index}' now holds {count:,} products. Run marker synced_at={run['run_started']}", flush=True)
    if not created:
        print("This index already existed: products not refreshed in this run keep an older synced_at "
              "and can be removed as stale.", flush=True)


if __name__ == "__main__":
    main()
