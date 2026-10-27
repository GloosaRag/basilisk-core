"""Thread-safe per-process caches for expensive loaders.

The server runs core calls in a worker-thread pool, so two cold requests
can reach a loader at the same time. A plain dict cache then loads the
same model twice (encoder ~20 s, each MarianMT pair a few seconds and
~300 MB) and the two copies race on assignment. `KeyedCache` gives each
key a single flight: the first caller builds, concurrent callers for the
same key wait for that result, other keys proceed in parallel.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable
from typing import Generic, TypeVar

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


class KeyedCache(Generic[K, V]):
    """Memo of `factory(key)` results with single-flight per key.

    A factory that raises caches nothing (the next call retries — a
    transient download failure must not stick for the process lifetime);
    the exception reaches the caller. `maxsize` bounds the entry count
    (least recently used evicted first); None means unbounded.
    """

    def __init__(self, maxsize: int | None = None) -> None:
        if maxsize is not None and maxsize < 1:
            raise ValueError(f"maxsize must be >= 1 or None, got {maxsize}")
        self.maxsize = maxsize
        self._data: OrderedDict[K, V] = OrderedDict()
        self._lock = threading.Lock()
        self._inflight: dict[K, threading.Lock] = {}

    def get_or_create(self, key: K, factory: Callable[[], V]) -> V:
        with self._lock:
            if key in self._data:
                self._data.move_to_end(key)
                return self._data[key]
            key_lock = self._inflight.setdefault(key, threading.Lock())
        with key_lock:
            # A concurrent caller may have filled the key while we waited.
            with self._lock:
                if key in self._data:
                    self._data.move_to_end(key)
                    return self._data[key]
            try:
                value = factory()
            finally:
                with self._lock:
                    self._inflight.pop(key, None)
            self.put(key, value)
            return value

    def get(self, key: K) -> V | None:
        """The cached value (marked recently used), or None."""
        with self._lock:
            if key not in self._data:
                return None
            self._data.move_to_end(key)
            return self._data[key]

    def put(self, key: K, value: V) -> None:
        """Store without single flight: for cheap, idempotent values."""
        with self._lock:
            self._data[key] = value
            self._data.move_to_end(key)
            if self.maxsize is not None:
                while len(self._data) > self.maxsize:
                    self._data.popitem(last=False)

    def snapshot_keys(self) -> list[K]:
        """Snapshot of the cached keys, least recently used first."""
        with self._lock:
            return list(self._data)

    def __contains__(self, key: object) -> bool:
        with self._lock:
            return key in self._data

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()
