"""Daily index merge: keeps searches fast.

The MongoDB sync adds products to the index in many small pieces ("segments"), and every
search has to look in each piece. Merging them into one piece per shard cut OpenSearch time
per search by about 25% in tests. A merge takes a few minutes and searches keep working
meanwhile (a bit slower), so it runs once a day at a quiet hour.

The API starts this from app.py. Settings (search_api/.env):
    INDEX_MERGE_AT=04:00     time of day, India time (IST); "off" turns the daily merge off

The merge is skipped when:
  - the index is already merged (one segment per shard, no deleted copies)
  - a merge is already running
  - the disk would come too close to full: OpenSearch stops accepting product updates
    at 95% disk use, so the merge must leave the disk at most 94% full

Run by hand:
    python Search/index_maintenance.py           # show the index state, what a merge would do, last log lines
    python Search/index_maintenance.py --now     # merge now

Logs: every line starts with "index merge" / "daily index merge" / "next index merge" and goes
to the API log (pm2 logs py_prod_search) and to logs/index_merge.log. While a merge runs, a
progress line is written every minute.
"""
import logging
import os
import sys
import threading
import time
from datetime import datetime, timedelta, timezone

if __name__ == "__main__":
    _here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, _here)
    from dotenv import load_dotenv
    for _env in (os.path.join(os.path.dirname(_here), ".env"), os.path.join(_here, ".env")):
        if os.path.isfile(_env):
            load_dotenv(_env)

from config import OPENSEARCH_INDEX, get_opensearch_client

log = logging.getLogger("index_merge")

IST = timezone(timedelta(hours=5, minutes=30))
MAX_DISK_USE_AFTER = 0.94       # OpenSearch blocks writes at 0.95
MERGE_TIMEOUT_SECONDS = 3 * 3600
_STATE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")
_started = False


def index_state(client, index: str) -> dict:
    """Segments per shard, deleted copies, largest shard and disk space of the OpenSearch node."""
    segments = {}
    for row in client.cat.segments(index=index, format="json", h="shard,prirep"):
        if row.get("prirep") == "p":
            segments[int(row["shard"])] = segments.get(int(row["shard"]), 0) + 1
    shards = client.cat.shards(index=index, format="json", bytes="b", h="shard,prirep,store")
    largest = max((int(s.get("store") or 0) for s in shards if s.get("prirep") == "p"), default=0)
    deleted = int(client.cat.indices(index=index, format="json", h="docs.deleted")[0].get("docs.deleted") or 0)
    disks = [n["fs"]["total"] for n in client.nodes.stats(metric="fs")["nodes"].values()]
    # The fullest node decides.
    disk = min(disks, key=lambda d: d["available_in_bytes"] / max(d["total_in_bytes"], 1))
    return {
        "segments_per_shard": dict(sorted(segments.items())),
        "deleted_docs": deleted,
        "largest_shard_bytes": largest,
        "disk_total_bytes": disk["total_in_bytes"],
        "disk_free_bytes": disk["available_in_bytes"],
    }


def merge_plan(state: dict) -> tuple:
    """(should_merge, reason)."""
    if all(n <= 1 for n in state["segments_per_shard"].values()) and state["deleted_docs"] == 0:
        return False, "already merged"
    total = state["disk_total_bytes"]
    # A merge writes the new copy of one shard before deleting the old one; 1.5x for margin.
    free_during = state["disk_free_bytes"] - 1.5 * state["largest_shard_bytes"]
    use_during = 1 - free_during / total if total else 1
    if use_during > MAX_DISK_USE_AFTER:
        return False, (f"not enough disk space: the merge would take the disk to {use_during:.0%} "
                       f"(limit {MAX_DISK_USE_AFTER:.0%}); free {state['disk_free_bytes'] / 2**30:.1f} GB")
    return True, f"disk use during merge at most {use_during:.0%}"


def merge_running(client) -> bool:
    tasks = client.tasks.list(actions="*forcemerge*")
    return any(node.get("tasks") for node in tasks.get("nodes", {}).values())


def _log_progress(index: str, started: float, done: threading.Event, every_seconds: int = 60):
    """While a merge runs: one log line a minute with the segments left per shard."""
    client = get_opensearch_client(timeout=30, max_retries=0)
    while not done.wait(every_seconds):
        try:
            segs = index_state(client, index)["segments_per_shard"]
            left = sum(1 for n in segs.values() if n > 1)
            log.info("index merge running: %.0f min, segments per shard %s (%d of %d shards still to merge)",
                     (time.monotonic() - started) / 60, segs, left, len(segs))
        except Exception as exc:
            log.info("index merge running: %.0f min (progress check failed: %s)", (time.monotonic() - started) / 60, exc)


def run_merge(index: str = OPENSEARCH_INDEX) -> str:
    """Merge the index if it needs it and it is safe. Returns what happened."""
    # No retries: a retried merge request would start a second merge.
    client = get_opensearch_client(timeout=MERGE_TIMEOUT_SECONDS, max_retries=0)
    try:
        if merge_running(client):
            return "skipped: a merge is already running"
        state = index_state(client, index)
        ok, reason = merge_plan(state)
        if not ok:
            return f"skipped: {reason}"
        log.info("index merge started: index=%s segments per shard=%s deleted copies=%s (%s)",
                 index, state["segments_per_shard"], state["deleted_docs"], reason)
        started = time.monotonic()
        done = threading.Event()
        threading.Thread(target=_log_progress, args=(index, started, done), name="index-merge-progress", daemon=True).start()
        try:
            client.indices.forcemerge(index=index, max_num_segments=1, request_timeout=MERGE_TIMEOUT_SECONDS)
        finally:
            done.set()
        after = index_state(client, index)
        return (f"merged in {(time.monotonic() - started) / 60:.1f} min: segments per shard "
                f"{state['segments_per_shard']} -> {after['segments_per_shard']}")
    except Exception as exc:  # never take the API down over maintenance
        log.exception("index merge failed")
        return f"failed: {exc}"


def _claim_today(index: str, day: str) -> bool:
    """True for exactly one API worker per day (the others see the file already exists)."""
    os.makedirs(_STATE_DIR, exist_ok=True)
    path = os.path.join(_STATE_DIR, f"index_merge_{index}_{day}.claimed")
    try:
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        return False
    # Drop claim files older than a week.
    cutoff = time.time() - 7 * 86400
    for name in os.listdir(_STATE_DIR):
        if name.startswith("index_merge_") and name.endswith(".claimed"):
            full = os.path.join(_STATE_DIR, name)
            try:
                if os.path.getmtime(full) < cutoff:
                    os.remove(full)
            except OSError:
                pass
    return True


def _next_run(now: datetime, hour: int, minute: int) -> datetime:
    run = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    return run if run > now else run + timedelta(days=1)


def _daily_loop(index: str, hour: int, minute: int, after_merge=None):
    while True:
        target = _next_run(datetime.now(IST), hour, minute)
        while (wait := (target - datetime.now(IST)).total_seconds()) > 0:
            time.sleep(min(wait, 60))
        day = target.strftime("%Y-%m-%d")
        if _claim_today(index, day):
            outcome = run_merge(index)
            log.info("daily index merge %s: %s", day, outcome)
            if after_merge and outcome.startswith("merged"):
                try:
                    after_merge()  # warm-up: the merge rewrote the index files, read them back in
                except Exception:
                    log.exception("after-merge step failed")
            log.info("next index merge: %s India time", _next_run(datetime.now(IST), hour, minute).strftime("%Y-%m-%d %H:%M"))
        else:
            log.info("daily index merge %s: taken by another API worker", day)


def _add_history_file(loggers=(log, logging.getLogger("warmup"))):
    """Also write the merge and warm-up log lines to logs/index_merge.log (kept when pm2 logs rotate)."""
    path = os.path.abspath(os.path.join(_STATE_DIR, "index_merge.log"))
    try:
        os.makedirs(_STATE_DIR, exist_ok=True)
    except OSError as exc:
        log.warning("cannot write %s: %s", path, exc)
        return
    for lg in loggers:
        if any(getattr(h, "baseFilename", None) == path for h in lg.handlers):
            continue
        try:
            handler = logging.FileHandler(path, encoding="utf-8")
            handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] pid=%(process)d %(message)s"))
            lg.addHandler(handler)
            lg.setLevel(logging.INFO)
        except OSError as exc:
            log.warning("cannot write %s: %s", path, exc)


def start_daily_merge(index: str = OPENSEARCH_INDEX, after_merge=None):
    """Start the daily merge in a background thread (once per process). after_merge() runs
    in the same thread after a merge that changed the index."""
    global _started
    setting = os.getenv("INDEX_MERGE_AT", "04:00").strip().lower()
    if _started or setting in ("", "off", "false", "0", "no"):
        return
    try:
        hour, minute = (int(x) for x in setting.split(":"))
        assert 0 <= hour < 24 and 0 <= minute < 60
    except Exception:
        log.warning("INDEX_MERGE_AT=%r is not HH:MM; daily index merge is off", setting)
        return
    _started = True
    _add_history_file()
    threading.Thread(target=_daily_loop, args=(index, hour, minute, after_merge), name="daily-index-merge", daemon=True).start()
    log.info("daily index merge scheduled at %02d:%02d India time for %s; next run %s", hour, minute, index,
             _next_run(datetime.now(IST), hour, minute).strftime("%Y-%m-%d %H:%M"))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    c = get_opensearch_client(timeout=60, max_retries=0)
    st = index_state(c, OPENSEARCH_INDEX)
    print(f"index {OPENSEARCH_INDEX}: segments per shard {st['segments_per_shard']}, deleted copies {st['deleted_docs']}, "
          f"largest shard {st['largest_shard_bytes'] / 2**30:.2f} GB, disk free {st['disk_free_bytes'] / 2**30:.1f} "
          f"of {st['disk_total_bytes'] / 2**30:.1f} GB")
    print("merge running now:", merge_running(c))
    print("plan:", merge_plan(st))
    history = os.path.join(_STATE_DIR, "index_merge.log")
    if os.path.isfile(history):
        with open(history, encoding="utf-8") as fh:
            lines = fh.readlines()[-8:]
        print(f"\nlast lines of {history}:")
        print("".join("  " + ln for ln in lines).rstrip())
    if "--now" in sys.argv:
        _add_history_file()
        log.info("merge started by hand: %s", run_merge(OPENSEARCH_INDEX))
