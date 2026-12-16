"""Warm-up: run the most popular searches after the daily index merge and after the API starts.

The first search that needs a piece of the index reads it from disk, which is slow (seconds).
A merge rewrites the index files and a restart empties the API's caches, so right after either,
the first users would wait. Running the searches people actually make, one at a time in the
background, reads exactly that data back into memory first.

Where the searches come from: the API counts what it is asked (record()), and each worker saves
its most frequent searches to logs/popular/ every 5 minutes. A warm-up adds up the files of the
last 7 days and runs the top WARMUP_QUERIES (default 300; 0 turns warm-up off). No list is kept
by hand.

Log lines start with "warm-up" (pm2 logs py_prod_search, and logs/index_merge.log).
"""
import json
import logging
import os
import statistics
import threading
import time
from collections import Counter

log = logging.getLogger("warmup")

WARMUP_QUERIES = max(0, int(os.getenv("WARMUP_QUERIES", "300")))
_LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")
_POPULAR_DIR = os.path.join(_LOG_DIR, "popular")
_SAVE_EVERY_SECONDS = 300
_KEEP_DAYS = 7
_MAX_TRACKED = 20000       # distinct searches counted per worker before the rarest are dropped
_SAVED_PER_WORKER = 2000

_counts = Counter()
_lock = threading.Lock()
_recording = False
_warm_lock = threading.Lock()


def record(text: str):
    """Count one search (normalized text). Cheap: a dict update."""
    if not text:
        return
    with _lock:
        _counts[text] += 1
        if len(_counts) > _MAX_TRACKED:
            keep = _counts.most_common(_MAX_TRACKED // 2)
            _counts.clear()
            _counts.update(dict(keep))


def _save():
    with _lock:
        top = dict(_counts.most_common(_SAVED_PER_WORKER))
    if not top:
        return
    os.makedirs(_POPULAR_DIR, exist_ok=True)
    path = os.path.join(_POPULAR_DIR, f"searches_{os.getpid()}.json")
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(top, fh, ensure_ascii=False)
    os.replace(tmp, path)


def _cleanup():
    cutoff = time.time() - _KEEP_DAYS * 86400
    try:
        for name in os.listdir(_POPULAR_DIR):
            full = os.path.join(_POPULAR_DIR, name)
            if os.path.getmtime(full) < cutoff:
                os.remove(full)
    except OSError:
        pass


def _save_loop():
    while True:
        time.sleep(_SAVE_EVERY_SECONDS)
        try:
            _save()
            _cleanup()
        except Exception as exc:
            log.warning("warm-up: could not save popular searches: %s", exc)


def start_recording():
    """Save this worker's counts every 5 minutes (once per process)."""
    global _recording
    if _recording or not WARMUP_QUERIES:
        return
    _recording = True
    threading.Thread(target=_save_loop, name="popular-searches", daemon=True).start()


def popular_searches(n: int) -> list:
    """The n most frequent searches of the last 7 days, all workers together."""
    total = Counter()
    cutoff = time.time() - _KEEP_DAYS * 86400
    try:
        names = os.listdir(_POPULAR_DIR)
    except OSError:
        names = []
    for name in names:
        full = os.path.join(_POPULAR_DIR, name)
        if not name.endswith(".json") or os.path.getmtime(full) < cutoff:
            continue
        try:
            with open(full, encoding="utf-8") as fh:
                total.update(json.load(fh))
        except (OSError, ValueError):
            continue
    with _lock:
        total.update(_counts)  # this worker's newest counts, not saved yet
    return [q for q, _ in total.most_common(n)]


def _claim(reason: str, within_seconds: int) -> bool:
    """One warm-up at a time across the API's workers; a second one within a few minutes is skipped."""
    os.makedirs(_LOG_DIR, exist_ok=True)
    path = os.path.join(_LOG_DIR, "warmup.claimed")
    try:
        if time.time() - os.path.getmtime(path) < within_seconds:
            return False
        os.remove(path)
    except FileNotFoundError:
        pass
    except OSError:
        return False
    try:
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        return True
    except FileExistsError:
        return False


def run_warmup(search_fn, reason: str, one_worker: bool = True):
    """Run the popular searches one at a time with search_fn(text). Never raises.
    one_worker: let only the first of the API's workers run it (for the warm-up at API start,
    which every worker triggers). The warm-up after a merge passes False: only the worker that
    merged calls it, and it must always run because the merge rewrote the index."""
    if not WARMUP_QUERIES or not _warm_lock.acquire(blocking=False):
        return
    try:
        if one_worker and not _claim(reason, within_seconds=600):
            log.info("warm-up (%s): skipped, another worker is doing it", reason)
            return
        queries = popular_searches(WARMUP_QUERIES)
        if not queries:
            log.info("warm-up (%s): skipped, no searches recorded yet", reason)
            return
        log.info("warm-up (%s): running %d popular searches", reason, len(queries))
        started = time.monotonic()
        times, failed = [], 0
        for q in queries:
            s = time.monotonic()
            try:
                search_fn(q)
                times.append((time.monotonic() - s) * 1000)
            except Exception:
                failed += 1
        log.info("warm-up (%s): %d searches in %.0f s (median %.0f ms, slowest %.0f ms%s)",
                 reason, len(times), time.monotonic() - started,
                 statistics.median(times) if times else 0, max(times) if times else 0,
                 f", {failed} failed" if failed else "")
    except Exception:
        log.exception("warm-up (%s) failed", reason)
    finally:
        _warm_lock.release()


def run_warmup_in_background(search_fn, reason: str, delay_seconds: float = 0):
    def _go():
        if delay_seconds:
            time.sleep(delay_seconds)
        run_warmup(search_fn, reason)
    threading.Thread(target=_go, name="warmup", daemon=True).start()
