"""Model residency manager.

Responsibilities
----------------
* Load NumPy weight files (``.npz``) from a local directory on demand.
* Account both *resident* and *loading* models against a configurable
  memory limit, using the full byte count of the actually opened weight
  file for each.
* Evict only *idle* resident models (no in-flight inference) when room is
  needed; if the request still does not fit, report "busy".
* Share a single in-flight load between concurrent requests for the same
  not-yet-resident model, without blocking inference on other models.
* Propagate load failures to every waiter of that model and release the
  reserved bytes so a later request can retry.
* Remember *content* failures (corrupted archive, missing arrays, bad
  shapes) under the identity of the file that produced them. Later
  requests for the same physical file fail fast with the same error —
  without re-reading the weights, reserving memory, or evicting models.
  Transient I/O failures (open/read errors) are never cached, and an
  atomic replacement of the file (new inode) always triggers a fresh
  cold load of the new content.

All state transitions happen under one asyncio lock; the actual disk I/O
and NumPy math run in worker threads so the event loop stays responsive.
"""

from __future__ import annotations

import asyncio
import logging
import os
import stat
import time
import zipfile
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

import numpy as np

logger = logging.getLogger("inference.manager")


class UnknownModelError(Exception):
    """No weight file exists for the requested model name."""


class BusyError(Exception):
    """The model does not fit in memory and no idle model can be evicted."""


class ModelLoadError(Exception):
    """The weight file exists but could not be loaded."""


class FeatureShapeError(Exception):
    """The feature vector does not match the model's input dimension."""


# Load failures caused by the *content* of the weight file — a corrupted
# zip archive, missing required arrays, inconsistent array shapes — are
# deterministic: re-reading the same file cannot succeed, so the error is
# cached under the file's identity. OSError (open/read failures such as a
# transient disk fault) is deliberately absent: those may succeed on
# retry and are never cached.
_CONTENT_LOAD_ERRORS = (ValueError, KeyError, EOFError, zipfile.BadZipFile)

# Bound on the negative-result cache. Entries are tiny (an identity plus
# an error message); the cap only guards against pathological churn of
# distinct bad files. Oldest entries are dropped first.
_MAX_BAD_FILE_ENTRIES = 1024


class LinearClassifier:
    """A minimal linear classifier backed by NumPy arrays.

    Weight files are uncompressed ``.npz`` archives with three arrays:
    ``W`` (n_features, n_classes), ``b`` (n_classes,) and ``labels``
    (n_classes,) of strings.
    """

    def __init__(self, W: np.ndarray, b: np.ndarray, labels: list[str]):
        self.W = W
        self.b = b
        self.labels = labels

    @classmethod
    def from_npz(cls, source: "str | os.PathLike | BinaryIO") -> "LinearClassifier":
        """Build a classifier from an uncompressed ``.npz`` archive.

        ``source`` may be a path or an already-open binary file object;
        in the latter case the archive is read from exactly that open
        file, so the caller controls which physical file is consumed.
        """
        with np.load(source, allow_pickle=False) as data:
            W = np.ascontiguousarray(data["W"], dtype=np.float32)
            b = np.ascontiguousarray(data["b"], dtype=np.float32)
            labels = [str(x) for x in data["labels"].tolist()]
        if W.ndim != 2 or b.shape != (W.shape[1],) or len(labels) != W.shape[1]:
            raise ValueError(
                f"inconsistent shapes: W{W.shape}, b{b.shape}, {len(labels)} labels"
            )
        return cls(W, b, labels)

    @property
    def n_features(self) -> int:
        return int(self.W.shape[0])

    def predict(self, features: np.ndarray) -> tuple[int, str, list[float]]:
        if features.ndim != 1 or features.shape[0] != self.n_features:
            got = features.shape[0] if features.ndim == 1 else features.shape
            raise FeatureShapeError(
                f"expected {self.n_features} features, got {got}"
            )
        scores = features @ self.W + self.b
        idx = int(np.argmax(scores))
        return idx, self.labels[idx], scores.astype(np.float64).tolist()


@dataclass(frozen=True)
class _FileIdentity:
    """Identity of one physical weight file.

    Keyed on the inode (device + inode number) so an atomic replacement
    (rename of a new file over the old path) counts as a *different*
    file, plus size and mtime so a stale entry can never match an
    unrelated file that happens to reuse a freed inode.
    """

    device: int
    inode: int
    size: int
    mtime_ns: int

    @classmethod
    def from_stat(cls, st: os.stat_result) -> "_FileIdentity":
        return cls(st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)


@dataclass
class _ResidentEntry:
    name: str
    classifier: LinearClassifier
    size_bytes: int
    inflight: int = 0  # number of in-flight inference calls using this model
    last_used: float = field(default_factory=time.monotonic)


class ModelManager:
    """Tracks resident/loading models and enforces the memory limit."""

    def __init__(self, model_dir: str | os.PathLike, memory_limit_bytes: int):
        if memory_limit_bytes <= 0:
            raise ValueError("memory_limit_bytes must be positive")
        self._dir = Path(model_dir)
        self._limit = int(memory_limit_bytes)
        self._resident: dict[str, _ResidentEntry] = {}
        self._loading: dict[str, asyncio.Task] = {}
        # Negative-result cache: identity of a bad weight file -> the load
        # error it produced. Only deterministic content failures are
        # stored here, never transient I/O errors.
        self._bad_files: "OrderedDict[_FileIdentity, str]" = OrderedDict()
        self._used_bytes = 0       # full weight bytes of resident models
        self._reserved_bytes = 0   # full weight bytes of models being loaded
        self._lock = asyncio.Lock()

    # ------------------------------------------------------------------ API

    async def infer(
        self, name: str, features: np.ndarray
    ) -> tuple[int, str, list[float]]:
        """Run one inference, loading the model first if necessary."""
        entry = await self._acquire(name)
        try:
            return await asyncio.to_thread(entry.classifier.predict, features)
        finally:
            async with self._lock:
                entry.inflight -= 1
                entry.last_used = time.monotonic()

    async def stats(self) -> dict:
        async with self._lock:
            return {
                "memory_limit_bytes": self._limit,
                "used_bytes": self._used_bytes,
                "reserved_bytes": self._reserved_bytes,
                "available_bytes": self._limit
                - self._used_bytes
                - self._reserved_bytes,
                "cached_bad_files": len(self._bad_files),
                "resident_models": [
                    {
                        "name": e.name,
                        "size_bytes": e.size_bytes,
                        "inflight": e.inflight,
                    }
                    for e in self._resident.values()
                ],
                "loading_models": sorted(self._loading),
            }

    async def list_models(self) -> list[dict]:
        paths = sorted(self._dir.glob("*.npz")) if self._dir.is_dir() else []
        async with self._lock:
            out = []
            for p in paths:
                name = p.stem
                try:
                    st = p.stat()
                except OSError:
                    continue  # vanished between glob and stat
                if name in self._resident:
                    state = "resident"
                elif name in self._loading:
                    state = "loading"
                elif _FileIdentity.from_stat(st) in self._bad_files:
                    state = "failed"
                else:
                    state = "absent"
                out.append({"name": name, "state": state, "size_bytes": st.st_size})
            return out

    # ------------------------------------------------------------- internal

    def _weight_path(self, name: str) -> tuple[Path, os.stat_result]:
        if (
            not name
            or name in (".", "..")
            or "/" in name
            or "\\" in name
            or "\x00" in name
        ):
            raise UnknownModelError(f"invalid model name: {name!r}")
        path = self._dir / f"{name}.npz"
        try:
            st = path.stat()
        except OSError as exc:  # missing file, missing dir, ...
            raise UnknownModelError(f"unknown model: {name!r}") from exc
        if not stat.S_ISREG(st.st_mode):
            raise UnknownModelError(f"unknown model: {name!r}")
        return path, st

    async def _acquire(self, name: str) -> _ResidentEntry:
        """Return a resident entry with its inflight count incremented.

        Concurrent requests for a non-resident model share one load task;
        waiters re-attach to the resident entry once the load completes.
        A request for a file that already failed to load (same physical
        file) reuses the cached error instead of loading again.
        """
        while True:
            async with self._lock:
                entry = self._resident.get(name)
                if entry is not None:
                    entry.inflight += 1
                    return entry
                task = self._loading.get(name)
                if task is None:
                    # We become the loader for this model.
                    path, st = self._weight_path(name)
                    cached = self._bad_files.get(_FileIdentity.from_stat(st))
                    if cached is not None:
                        # The same bad file: fail fast with the recorded
                        # error. No weight reading, no memory reservation,
                        # no eviction of resident models.
                        raise ModelLoadError(cached)
                    task = asyncio.create_task(self._load(name, path))
                    task.add_done_callback(self._consume_load_result)
                    self._loading[name] = task
            # Wait outside the lock. shield() keeps the shared load running
            # even if this particular waiter is cancelled.
            await asyncio.shield(task)
            # Loaded (or another waiter finished it): loop to attach to the
            # resident entry. Load failures raise ModelLoadError out of the
            # shield to every waiter.

    def _evict_idle_locked(self, needed: int, incoming: str) -> None:
        """Evict LRU idle models until ``needed`` bytes fit, else raise Busy."""
        while self._used_bytes + self._reserved_bytes + needed > self._limit:
            idle = [e for e in self._resident.values() if e.inflight == 0]
            if not idle:
                raise BusyError(
                    f"model {incoming!r} needs {needed} bytes but only "
                    f"{self._limit - self._used_bytes - self._reserved_bytes} "
                    f"are free and no resident model is idle"
                )
            victim = min(idle, key=lambda e: e.last_used)
            logger.info(
                "evicting idle model %r (%d bytes) to make room for %r",
                victim.name,
                victim.size_bytes,
                incoming,
            )
            self._used_bytes -= victim.size_bytes
            del self._resident[victim.name]

    @staticmethod
    def _open_weight_file(path: Path) -> tuple[BinaryIO, "_FileIdentity", int]:
        """Open a weight file and identify the physical file opened.

        Returns the open binary file plus its identity and full byte
        count, both taken from ``fstat`` of the opened descriptor: even
        if the path is atomically replaced a moment later, these describe
        the file that will actually be read.
        """
        f = open(path, "rb")
        try:
            st = os.fstat(f.fileno())
        except BaseException:
            f.close()
            raise
        return f, _FileIdentity.from_stat(st), st.st_size

    def _cache_bad_file_locked(self, identity: _FileIdentity, message: str) -> None:
        self._bad_files[identity] = message
        self._bad_files.move_to_end(identity)
        while len(self._bad_files) > _MAX_BAD_FILE_ENTRIES:
            self._bad_files.popitem(last=False)

    async def _load(self, name: str, path: Path) -> _ResidentEntry:
        weight_file: BinaryIO | None = None
        identity: _FileIdentity | None = None
        size = 0
        reserved = False
        try:
            # Phase 1: open the file and fstat it (worker thread). A
            # transient open failure (OSError) leaves no reservation
            # behind and is never cached, so a later request may retry.
            weight_file, identity, size = await asyncio.to_thread(
                self._open_weight_file, path
            )
            # Phase 2: under the lock, account the *opened* file. The
            # limit is enforced against its full byte count; the bad-file
            # check uses its identity, so a file swapped in (or rolled
            # back) between the path stat and the open is still caught.
            async with self._lock:
                cached = self._bad_files.get(identity)
                if cached is None:
                    self._evict_idle_locked(size, incoming=name)
                    self._reserved_bytes += size
                    reserved = True
            if cached is not None:
                # Known-bad file (e.g. a rollback deploy brought it back):
                # same recorded error, no eviction and no reservation.
                raise ModelLoadError(cached)
            # Phase 3: read and parse the opened file (worker thread).
            classifier = await asyncio.to_thread(
                LinearClassifier.from_npz, weight_file
            )
        except Exception as exc:
            async with self._lock:
                self._loading.pop(name, None)
                if reserved:
                    self._reserved_bytes -= size  # release for retries
                if (
                    identity is not None
                    and not isinstance(exc, (BusyError, ModelLoadError))
                    and isinstance(exc, _CONTENT_LOAD_ERRORS)
                ):
                    # Deterministic content failure: blame the file that
                    # was actually opened, even if the path has since been
                    # atomically replaced by a different file.
                    message = f"failed to load model {name!r}: {exc}"
                    self._cache_bad_file_locked(identity, message)
            if isinstance(exc, (BusyError, ModelLoadError)):
                raise
            logger.error("loading model %r failed: %s", name, exc)
            raise ModelLoadError(f"failed to load model {name!r}: {exc}") from exc
        finally:
            if weight_file is not None:
                weight_file.close()
        async with self._lock:
            self._loading.pop(name, None)
            self._reserved_bytes -= size
            self._used_bytes += size
            entry = _ResidentEntry(
                name=name, classifier=classifier, size_bytes=size
            )
            self._resident[name] = entry
        logger.info("model %r is now resident (%d bytes)", name, size)
        return entry

    @staticmethod
    def _consume_load_result(task: asyncio.Task) -> None:
        # Retrieve the outcome so an unwatched failed task does not trigger
        # "Task exception was never retrieved" warnings. Waiters still get
        # the exception through their own ``await``.
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.debug("shared load task finished with error: %s", exc)
