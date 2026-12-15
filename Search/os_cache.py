"""Short-lived cache in front of OpenSearch searches.

A search runs several OpenSearch queries (spelling check, category vote, main query, fallbacks),
and popular queries repeat them all within minutes. Identical search bodies are answered from
memory for SEARCH_CACHE_TTL_SECONDS (5 minutes by default); everything else on the client
(index, bulk, delete, ...) passes straight through, and writes made through it clear the cache.
"""
import hashlib
import json
import os
import pickle
import threading
import time
from collections import OrderedDict

SEARCH_CACHE_TTL_SECONDS = max(0, int(os.getenv("SEARCH_CACHE_TTL_SECONDS", "300")))
_CACHE_MAX_BYTES = max(0, int(os.getenv("SEARCH_OS_CACHE_MB", "64"))) * 1024 * 1024

_WRITE_METHODS = {"index", "bulk", "delete", "delete_by_query", "update", "update_by_query", "create"}


class TTLCache:
    """Small thread-safe dict whose entries expire after SEARCH_CACHE_TTL_SECONDS.
    For decisions worked out from search results (word counts, brand checks, category votes)."""

    _MISSING = object()

    def __init__(self, max_entries: int, ttl_seconds: int = SEARCH_CACHE_TTL_SECONDS):
        self._max = max_entries
        self._ttl = ttl_seconds
        self._entries = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key, default=None):
        if not self._ttl:
            return default
        with self._lock:
            entry = self._entries.get(key, self._MISSING)
            if entry is self._MISSING:
                return default
            expires_at, value = entry
            if expires_at <= time.monotonic():
                del self._entries[key]
                return default
            self._entries.move_to_end(key)
            return value

    def __contains__(self, key):
        return self.get(key, self._MISSING) is not self._MISSING

    def set(self, key, value):
        if not self._ttl:
            return
        with self._lock:
            self._entries[key] = (time.monotonic() + self._ttl, value)
            self._entries.move_to_end(key)
            while len(self._entries) > self._max:
                self._entries.popitem(last=False)

    def clear(self):
        with self._lock:
            self._entries.clear()


class CachedSearchClient:
    """Wraps an OpenSearch client; search(index=..., body=...) results are cached by body.

    Results are stored pickled and unpickled on every hit, so callers may modify the hits
    they get back (the engine adds flags to them) without changing the cached copy.
    """

    def __init__(self, client, ttl_seconds: int = SEARCH_CACHE_TTL_SECONDS, max_bytes: int = _CACHE_MAX_BYTES):
        if isinstance(client, CachedSearchClient):  # never cache twice
            client = client._client
        self._client = client
        self._ttl = ttl_seconds
        self._max_bytes = max_bytes
        self._entries = OrderedDict()  # key -> (expires_at, blob)
        self._bytes = 0
        self._lock = threading.Lock()

    def search(self, index=None, body=None, **kwargs):
        if not self._ttl or not self._max_bytes or body is None or kwargs:
            return self._client.search(index=index, body=body, **kwargs)
        try:
            raw_key = json.dumps([index, body], sort_keys=True, separators=(",", ":"), default=str)
        except (TypeError, ValueError):
            return self._client.search(index=index, body=body)
        key = hashlib.blake2b(raw_key.encode("utf-8"), digest_size=16).digest()

        now = time.monotonic()
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None:
                expires_at, blob = entry
                if expires_at > now:
                    self._entries.move_to_end(key)
                    return pickle.loads(blob)
                self._drop(key)

        res = self._client.search(index=index, body=body)
        blob = pickle.dumps(res, protocol=pickle.HIGHEST_PROTOCOL)
        if len(blob) <= self._max_bytes // 8:
            with self._lock:
                if key in self._entries:
                    self._drop(key)
                self._entries[key] = (time.monotonic() + self._ttl, blob)
                self._bytes += len(blob)
                while self._bytes > self._max_bytes and self._entries:
                    self._drop(next(iter(self._entries)))
        return res

    def _drop(self, key):
        _, blob = self._entries.pop(key)
        self._bytes -= len(blob)

    def clear(self):
        with self._lock:
            self._entries.clear()
            self._bytes = 0

    def __getattr__(self, name):
        attr = getattr(self._client, name)
        if name in _WRITE_METHODS and callable(attr):
            def _write_then_clear(*args, **kwargs):
                try:
                    return attr(*args, **kwargs)
                finally:
                    self.clear()
            return _write_then_clear
        return attr
