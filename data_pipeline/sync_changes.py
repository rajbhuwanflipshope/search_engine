"""
Copy only what changed in MongoDB price_graph into the search index, gently, while the API runs.

Each run reads the products whose update_time is newer than the last run, builds each one the
same way sync_mongo_to_opensearch.py does, compares it with the copy already in the index, and
writes only:
  - new products (searchable in Mongo, not yet in the index), and
  - changed products: title, brand, category, sub-category, price, store, rating or rating count
    differ, or popularity moved by --pop-step or more.
Products that are unchanged are left alone. Nothing is ever deleted.

Without disturbing the API:
  - writes are capped at --max-rate products a second,
  - before every read or write it waits while searches are running in OpenSearch,
  - it waits while the daily index merge runs,
  - the index refreshes every 30 s during the run (restored afterwards), so search caches are not
    thrown away every second.

  # count what would change, write nothing
  python -u data_pipeline/sync_changes.py --dry-run

  # copy the changes (run it nightly from cron, before the 04:00 merge)
  python -u data_pipeline/sync_changes.py

The first run starts from the time of the last full sync (the index's newest synced_at). Each run
saves where it got to in sync_state/changes_<index>.json, so a stopped run carries on from there.
update_time in price_graph is India time text ("2026-12-18 15:03:50").
"""
import argparse
import json
import os
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from opensearchpy import helpers

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

import data_pipeline.sync_mongo_to_opensearch as full_sync  # noqa: E402  (same document rules)
from Search.config import OPENSEARCH_INDEX, get_mongo_collection, get_opensearch_client  # noqa: E402
from Search.index_maintenance import merge_running  # noqa: E402

IST = timezone(timedelta(hours=5, minutes=30))
TIME_FMT = "%Y-%m-%d %H:%M:%S"
STATE_DIR = BASE_DIR / "sync_state"
COMPARE_FIELDS = ("title", "brand", "category", "sub_cat_id", "price", "sid", "pid", "rating", "rating_count")
NUMERIC_FIELDS = ("price", "rating", "rating_count")
MONGO_FIELDS = {"_id": 1, "pid": 1, "title": 1, "category": 1, "sub_cat_id": 1, "brand": 1, "price": 1,
                "sid": 1, "rating": 1, "rating_count": 1, "data": 1, "update_time": 1}
OVERLAP = timedelta(minutes=15)  # re-read a little before the last run's end; unchanged products cost no writes
SYNC_REFRESH = "30s"


def log(msg: str):
    print(f"[{datetime.now(IST):%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


# ---------------------------------------------------------------- state and lock

def read_state(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def write_state(path: Path, state: dict):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def take_lock(path: Path):
    """An OS file lock: released by the OS when this process ends, however it ends."""
    fh = open(path, "a+")
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        return None
    return fh


# ---------------------------------------------------------------- staying out of the API's way

def searches_running(client) -> int:
    try:
        rows = client.cat.thread_pool(thread_pool_patterns="search", h="active,queue", format="json")
        return sum(int(r.get("active") or 0) + int(r.get("queue") or 0) for r in rows)
    except Exception:
        return 0


def yield_to_api(client, stats: dict, max_wait: float = 10.0):
    """Wait (up to max_wait seconds at a time) while OpenSearch is answering searches."""
    waited = 0.0
    while waited < max_wait and searches_running(client):
        time.sleep(0.25)
        waited += 0.25
    stats["waited_for_searches_s"] += waited


def wait_for_merge(client):
    announced = False
    while True:
        try:
            if not merge_running(client):
                return
        except Exception:
            return
        if not announced:
            log("the daily index merge is running; waiting for it to finish")
            announced = True
        time.sleep(60)


class RateLimit:
    def __init__(self, per_second: float):
        self.gap = 1.0 / per_second if per_second > 0 else 0.0
        self.next_at = time.monotonic()

    def take(self, n: int):
        now = time.monotonic()
        if self.next_at > now:
            time.sleep(self.next_at - now)
        self.next_at = max(self.next_at, now) + n * self.gap


# ---------------------------------------------------------------- comparing

def lookup_extra_ratings(db, docs: list) -> dict:
    """Ratings kept outside price_graph, for this batch only (site_deals first, then product_specifications)."""
    want = set()
    for d in docs:
        if not full_sync.pos_float(d.get("rating")) and not full_sync.pos_int(d.get("rating_count")):
            try:
                want.add((int(d["sid"]), str(d["pid"])))
            except (KeyError, TypeError, ValueError):
                pass
    extra = {}
    if not want:
        return extra
    sids = sorted({s for s, _ in want})
    pids = sorted({p for _, p in want})
    for coll in ("site_deals", "product_specifications"):
        for d in db[coll].find({"sid": {"$in": sids + [str(s) for s in sids]}, "pid": {"$in": pids}},
                               {"sid": 1, "pid": 1, "rating": 1, "rating_count": 1}):
            try:
                k = (int(d["sid"]), str(d["pid"]))
            except (KeyError, TypeError, ValueError):
                continue
            if k not in want or k in extra:
                continue
            r, rc = full_sync.pos_float(d.get("rating")), full_sync.pos_int(d.get("rating_count"))
            if r > 0 or rc > 0:
                extra[k] = (r, rc)
    return extra


def changed_fields(old: dict, new: dict, pop_step: float) -> list:
    out = []
    for f in COMPARE_FIELDS:
        a, b = old.get(f), new.get(f)
        if f in NUMERIC_FIELDS:
            try:
                same = float(a or 0) == float(b or 0)
            except (TypeError, ValueError):
                same = a == b
        else:
            same = (a or None) == (b or None)
        if not same:
            out.append(f)
    if abs(float(old.get("popularity") or 0) - float(new.get("popularity") or 0)) >= pop_step:
        out.append("popularity")
    return out


# ---------------------------------------------------------------- main

def start_time(client, index: str, state: dict) -> str:
    if state.get("done_until"):
        return state["done_until"]
    res = client.search(index=index, body={"size": 0, "aggs": {"t": {"max": {"field": "synced_at"}}}})
    ms = (res.get("aggregations", {}).get("t") or {}).get("value")
    if not ms:
        raise SystemExit("No saved progress and the index has no synced_at: run the full sync once, "
                         "or pass --since 'YYYY-MM-DD HH:MM:SS' (India time).")
    return datetime.fromtimestamp(ms / 1000, IST).strftime(TIME_FMT)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", default=OPENSEARCH_INDEX)
    ap.add_argument("--dry-run", action="store_true", help="count what would be written; write nothing")
    ap.add_argument("--since", help="start from this India time ('YYYY-MM-DD HH:MM:SS') instead of saved progress")
    ap.add_argument("--max-rate", type=float, default=200, help="most products written per second (default 200)")
    ap.add_argument("--batch", type=int, default=500, help="products compared per step (default 500)")
    ap.add_argument("--pop-step", type=float, default=0.02,
                    help="rewrite for popularity alone only when it moved by this much (default 0.02)")
    ap.add_argument("--limit", type=int, default=0, help="stop after reading this many products (testing)")
    args = ap.parse_args()

    STATE_DIR.mkdir(exist_ok=True)
    state_file = STATE_DIR / f"changes_{args.index}.json"
    lock = take_lock(STATE_DIR / f"changes_{args.index}.lock")
    if lock is None:
        log("another sync_changes run is still going; exiting")
        return

    client = get_opensearch_client(timeout=120, max_retries=3)
    col = get_mongo_collection(30000)
    db = col.database
    state = read_state(state_file)

    since = args.since or start_time(client, args.index, state)
    since_dt = datetime.strptime(since, TIME_FMT)
    read_from = (since_dt - (timedelta(0) if args.since else OVERLAP)).strftime(TIME_FMT)
    until = (datetime.now(IST) - timedelta(minutes=1)).strftime(TIME_FMT)
    run_started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    full_sync._W.update(index=args.index, run_started=run_started, taxonomy=full_sync.load_taxonomy(db), extra={})
    today = date.today()

    query = {
        "update_time": {"$gte": read_from, "$lt": until},
        "title": {"$exists": True, "$ne": None},
        "category": {"$exists": True, "$ne": None},
        "sub_cat_id": {"$exists": True, "$ne": None},
        "price": {"$exists": True, "$ne": None},
        "pid": {"$exists": True, "$ne": None},
        "sid": {"$in": full_sync.TARGET_STORE_IDS},
    }
    log(f"{'DRY RUN: ' if args.dry_run else ''}products updated in Mongo from {read_from} to {until} "
        f"(India time), index {args.index}")

    stats = {"read": 0, "skipped_by_rules": 0, "unchanged": 0, "new": 0, "changed": 0,
             "written": 0, "failed": 0, "waited_for_searches_s": 0.0}
    fields = {}
    restore_refresh = None
    if not args.dry_run:
        wait_for_merge(client)
        current = (client.indices.get_settings(index=args.index, name="index.refresh_interval")
                   .get(args.index, {}).get("settings", {}).get("index", {}).get("refresh_interval"))
        # A run that was killed may have left 30s behind: put back what that run saw.
        restore_refresh = state.get("refresh_to_restore") or current or "1s"
        state["refresh_to_restore"] = restore_refresh
        write_state(state_file, state)  # saved before the change, so a killed run can still be undone
        if current != SYNC_REFRESH:
            client.indices.put_settings(index=args.index, body={"index": {"refresh_interval": SYNC_REFRESH}})

    limiter = RateLimit(args.max_rate)
    last_report = time.monotonic()
    started = time.monotonic()
    last_time = None
    finished = False

    def flush(batch: list):
        nonlocal last_time
        if not batch:
            return
        full_sync._W["extra"] = lookup_extra_ratings(db, batch)
        built = {}
        for d in batch:
            action, skip = full_sync._build_doc(d, today)
            if skip:
                stats["skipped_by_rules"] += 1
            else:
                built[action["_id"]] = action
        if built:
            yield_to_api(client, stats)
            got = client.mget(index=args.index, body={"ids": list(built)},
                              _source_includes=list(COMPARE_FIELDS) + ["popularity"])["docs"]
            to_write = []
            for g in got:
                action = built[g["_id"]]
                if not g.get("found"):
                    stats["new"] += 1
                    to_write.append(action)
                    continue
                diff = changed_fields(g.get("_source") or {}, action["_source"], args.pop_step)
                if diff:
                    stats["changed"] += 1
                    for f in diff:
                        fields[f] = fields.get(f, 0) + 1
                    to_write.append(action)
                else:
                    stats["unchanged"] += 1
            if to_write and not args.dry_run:
                wait_for_merge(client)
                limiter.take(len(to_write))
                yield_to_api(client, stats)
                for ok, item in helpers.streaming_bulk(client, to_write, chunk_size=len(to_write), max_retries=3,
                                                       raise_on_error=False, raise_on_exception=False,
                                                       request_timeout=120):
                    stats["written" if ok else "failed"] += 1
                    if not ok:
                        log(f"write failed: {json.dumps(item, default=str)[:300]}")
        last_time = batch[-1].get("update_time") or last_time
        if not args.dry_run and last_time:
            state["done_until"] = last_time  # sorted by update_time: everything before it is done
            write_state(state_file, state)

    try:
        cursor = (col.find(query, MONGO_FIELDS, hint="update_time_-1", batch_size=1000, no_cursor_timeout=True)
                  .sort("update_time", 1))
        try:
            batch = []
            for d in cursor:
                stats["read"] += 1
                batch.append(d)
                if len(batch) >= args.batch:
                    flush(batch)
                    batch = []
                if time.monotonic() - last_report >= 60:
                    last_report = time.monotonic()
                    log(f"up to {last_time}: {stats} changed fields {fields}")
                if args.limit and stats["read"] >= args.limit:
                    break
            flush(batch)
            finished = not args.limit
        finally:
            cursor.close()
    finally:
        if not args.dry_run:
            if finished:
                state["done_until"] = until
            client.indices.put_settings(index=args.index, body={"index": {"refresh_interval": restore_refresh}})
            state.pop("refresh_to_restore", None)
            state["last_run"] = {"finished": finished, "ended": datetime.now(IST).strftime(TIME_FMT), **stats}
            write_state(state_file, state)
        mins = (time.monotonic() - started) / 60
        log(f"{'DRY RUN ' if args.dry_run else ''}{'done' if finished else 'stopped'} in {mins:.1f} min: "
            f"{stats['read']:,} read, {stats['new']:,} new, {stats['changed']:,} changed, "
            f"{stats['unchanged']:,} unchanged, {stats['skipped_by_rules']:,} skipped by the sync's rules, "
            f"{stats['written']:,} written, {stats['failed']:,} failed, "
            f"{stats['waited_for_searches_s']:.0f} s waiting for searches")
        log(f"changed fields: {fields}")
        lock.close()


if __name__ == "__main__":
    main()
