"""Unit tests for the ModelManager concurrency and memory semantics."""

from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path

import pytest

from app.manager import (
    BusyError,
    FeatureShapeError,
    LinearClassifier,
    ModelLoadError,
    ModelManager,
    UnknownModelError,
)
from util import atomic_replace_model, features, write_model


def run(coro):
    return asyncio.run(coro)


async def wait_for(predicate, timeout=5.0):
    """Poll a 0-arg async predicate until it is truthy."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if await predicate():
            return True
        await asyncio.sleep(0.01)
    return False


# ------------------------------------------------------------------ basics


def test_infer_basic(model_dir):
    size = write_model(model_dir, "a")
    mgr = ModelManager(model_dir, memory_limit_bytes=1 << 20)

    async def scenario():
        idx, label, scores = await mgr.infer("a", features())
        assert label == f"a_cls{idx}"
        assert len(scores) == 3
        st = await mgr.stats()
        assert st["used_bytes"] == size
        assert st["reserved_bytes"] == 0
        assert st["resident_models"][0]["inflight"] == 0

    run(scenario())


def test_unknown_model(model_dir):
    mgr = ModelManager(model_dir, memory_limit_bytes=1 << 20)
    with pytest.raises(UnknownModelError):
        run(mgr.infer("ghost", features()))


def test_path_traversal_rejected(model_dir):
    mgr = ModelManager(model_dir, memory_limit_bytes=1 << 20)
    with pytest.raises(UnknownModelError):
        run(mgr.infer("../etc/passwd", features()))


def test_feature_shape_mismatch(model_dir):
    write_model(model_dir, "a", n_features=8)
    mgr = ModelManager(model_dir, memory_limit_bytes=1 << 20)
    with pytest.raises(FeatureShapeError):
        run(mgr.infer("a", features(9)))


# ---------------------------------------------------------- shared loading


def test_concurrent_requests_share_one_load(model_dir, monkeypatch):
    write_model(model_dir, "a")
    mgr = ModelManager(model_dir, memory_limit_bytes=1 << 20)

    calls = []
    orig = LinearClassifier.from_npz

    def slow_load(path):
        calls.append(path)
        time.sleep(0.1)  # runs in a worker thread
        return orig(path)

    monkeypatch.setattr(
        LinearClassifier, "from_npz", staticmethod(slow_load)
    )

    async def scenario():
        return await asyncio.gather(*[mgr.infer("a", features()) for _ in range(5)])

    results = run(scenario())
    assert len(results) == 5
    assert len(calls) == 1, "concurrent requests must share a single load"


def test_resident_models_keep_inferring_while_another_loads(
    model_dir, monkeypatch
):
    write_model(model_dir, "a")
    write_model(model_dir, "b")
    mgr = ModelManager(model_dir, memory_limit_bytes=1 << 20)

    orig = LinearClassifier.from_npz

    def slow_load(source):
        # from_npz receives the already-open weight file.
        if Path(source.name).stem == "b":
            time.sleep(0.4)
        return orig(source)

    monkeypatch.setattr(
        LinearClassifier, "from_npz", staticmethod(slow_load)
    )

    async def b_loading():
        return "b" in (await mgr.stats())["loading_models"]

    async def scenario():
        await mgr.infer("a", features())  # a becomes resident
        t_b = asyncio.create_task(mgr.infer("b", features()))
        assert await wait_for(b_loading)
        t0 = time.monotonic()
        await mgr.infer("a", features())  # must not wait for b's load
        assert time.monotonic() - t0 < 0.3
        await t_b

    run(scenario())


# ------------------------------------------------------------- load failure


def test_load_failure_reaches_all_waiters_and_releases_reservation(model_dir):
    (model_dir / "bad.npz").write_bytes(b"this is not a real npz file")
    mgr = ModelManager(model_dir, memory_limit_bytes=1 << 20)

    async def scenario():
        results = await asyncio.gather(
            *[mgr.infer("bad", features()) for _ in range(3)],
            return_exceptions=True,
        )
        assert all(isinstance(r, ModelLoadError) for r in results)
        st = await mgr.stats()
        assert st["reserved_bytes"] == 0, "reservation must be released"
        assert st["loading_models"] == []
        assert st["resident_models"] == []

        # Fix the file: a later request retries and succeeds.
        write_model(model_dir, "bad")
        idx, label, _ = await mgr.infer("bad", features())
        assert label == f"bad_cls{idx}"

    run(scenario())


# ------------------------------------------------------- bad-file caching


def test_bad_file_error_is_cached_and_skips_read_reservation_and_eviction(
    model_dir, monkeypatch
):
    size_a = write_model(model_dir, "a")
    (model_dir / "bad.npz").write_bytes(b"this is not a real npz file")
    size_bad = (model_dir / "bad.npz").stat().st_size
    # Room for exactly one file: the first failed load legitimately evicts
    # "a", but every *cached* failure afterwards must leave "a" alone.
    mgr = ModelManager(model_dir, memory_limit_bytes=max(size_a, size_bad))

    loaded_names = []
    orig = LinearClassifier.from_npz

    def counting_load(source):
        loaded_names.append(Path(source.name).stem)
        return orig(source)

    monkeypatch.setattr(
        LinearClassifier, "from_npz", staticmethod(counting_load)
    )

    async def scenario():
        await mgr.infer("a", features())  # a becomes resident
        with pytest.raises(ModelLoadError) as first:
            await mgr.infer("bad", features())
        assert loaded_names.count("bad") == 1
        st = await mgr.stats()
        assert st["reserved_bytes"] == 0
        assert st["cached_bad_files"] == 1

        await mgr.infer("a", features())  # a is resident again
        for _ in range(3):
            with pytest.raises(ModelLoadError) as again:
                await mgr.infer("bad", features())
            assert str(again.value) == str(first.value), "same load error"
        assert loaded_names.count("bad") == 1, "bad file must not be re-read"
        st = await mgr.stats()
        assert st["reserved_bytes"] == 0, "no reservation for a cached error"
        assert [m["name"] for m in st["resident_models"]] == ["a"], (
            "a cached bad-file error must not evict resident models"
        )
        # The resident model keeps inferring throughout.
        idx, label, _ = await mgr.infer("a", features())
        assert label == f"a_cls{idx}"

    run(scenario())


def test_concurrent_waiters_share_one_failure_and_later_requests_use_cache(
    model_dir,
):
    (model_dir / "bad.npz").write_bytes(b"not an npz")
    mgr = ModelManager(model_dir, memory_limit_bytes=1 << 20)

    async def scenario():
        results = await asyncio.gather(
            *[mgr.infer("bad", features()) for _ in range(4)],
            return_exceptions=True,
        )
        assert all(isinstance(r, ModelLoadError) for r in results)
        assert len({str(r) for r in results}) == 1, "same error for all"
        # A late request gets the cached copy of that very error.
        with pytest.raises(ModelLoadError) as late:
            await mgr.infer("bad", features())
        assert str(late.value) == str(results[0])

    run(scenario())


def test_transient_open_failure_is_not_cached_and_retryable(
    model_dir, monkeypatch
):
    write_model(model_dir, "a")
    mgr = ModelManager(model_dir, memory_limit_bytes=1 << 20)

    orig_open = ModelManager._open_weight_file
    attempts = {"n": 0}

    def flaky_open(path):
        attempts["n"] += 1
        if attempts["n"] <= 2:
            raise OSError("transient disk fault")
        return orig_open(path)

    monkeypatch.setattr(
        ModelManager, "_open_weight_file", staticmethod(flaky_open)
    )

    async def scenario():
        for _ in range(2):
            with pytest.raises(ModelLoadError):
                await mgr.infer("a", features())
            st = await mgr.stats()
            assert st["reserved_bytes"] == 0, "reservation must be released"
            assert st["cached_bad_files"] == 0, "transient errors not cached"
        # The fault is gone: the next request performs a real load.
        idx, label, _ = await mgr.infer("a", features())
        assert label == f"a_cls{idx}"
        assert attempts["n"] == 3

    run(scenario())


def test_transient_read_failure_is_not_cached_and_retryable(
    model_dir, monkeypatch
):
    write_model(model_dir, "a")
    mgr = ModelManager(model_dir, memory_limit_bytes=1 << 20)

    orig = LinearClassifier.from_npz
    fail = {"on": True}

    def flaky_load(source):
        if fail["on"]:
            raise OSError("interrupted read")
        return orig(source)

    monkeypatch.setattr(LinearClassifier, "from_npz", staticmethod(flaky_load))

    async def scenario():
        with pytest.raises(ModelLoadError):
            await mgr.infer("a", features())
        st = await mgr.stats()
        assert st["reserved_bytes"] == 0
        assert st["cached_bad_files"] == 0
        fail["on"] = False
        idx, label, _ = await mgr.infer("a", features())
        assert label == f"a_cls{idx}"

    run(scenario())


# ----------------------------------------------------- atomic replacement


def test_atomic_replacement_is_picked_up_by_next_cold_load(model_dir):
    (model_dir / "m.npz").write_bytes(b"bad contents")
    mgr = ModelManager(model_dir, memory_limit_bytes=1 << 20)

    async def scenario():
        with pytest.raises(ModelLoadError):
            await mgr.infer("m", features())
        assert (await mgr.stats())["cached_bad_files"] == 1
        # Deploy a fixed file: temp file + atomic rename (new inode).
        atomic_replace_model(model_dir, "m")
        idx, label, _ = await mgr.infer("m", features())
        assert label == f"m_cls{idx}"

    run(scenario())


def test_failure_is_attributed_to_the_file_actually_read(
    model_dir, monkeypatch
):
    # v1 is bad. While its load is in flight the path is atomically
    # replaced by a good v2. The in-flight load fails against v1, so the
    # cached error must be recorded for v1 — the next request loads v2.
    (model_dir / "m.npz").write_bytes(b"bad v1 contents")
    mgr = ModelManager(model_dir, memory_limit_bytes=1 << 20)

    orig = LinearClassifier.from_npz
    started = threading.Event()
    proceed = threading.Event()

    def slow_load(source):
        if not started.is_set():
            started.set()  # the file is already open at this point
            assert proceed.wait(timeout=10)
        return orig(source)

    monkeypatch.setattr(LinearClassifier, "from_npz", staticmethod(slow_load))

    async def scenario():
        t = asyncio.create_task(mgr.infer("m", features()))
        while not started.is_set():
            await asyncio.sleep(0.01)
        # The load has opened v1; now swap the path to a good v2.
        atomic_replace_model(model_dir, "m")
        proceed.set()
        with pytest.raises(ModelLoadError):
            await t
        # The failure was blamed on v1: v2 is loaded fresh, not blocked
        # by a stale cache entry.
        idx, label, _ = await mgr.infer("m", features())
        assert label == f"m_cls{idx}"

    run(scenario())


def test_memory_accounting_uses_the_opened_file_bytes(model_dir, monkeypatch):
    size_v1 = write_model(model_dir, "m", n_classes=4)
    mgr = ModelManager(model_dir, memory_limit_bytes=size_v1)

    orig = LinearClassifier.from_npz
    swapped = {"done": False}

    def swapping_load(source):
        if not swapped["done"]:
            swapped["done"] = True
            # Replace the file *after* the load opened it: the in-flight
            # load still reads — and must account — v1's bytes.
            atomic_replace_model(model_dir, "m", n_classes=3)
        return orig(source)

    monkeypatch.setattr(
        LinearClassifier, "from_npz", staticmethod(swapping_load)
    )

    async def scenario():
        await mgr.infer("m", features())
        size_v2 = (model_dir / "m.npz").stat().st_size
        assert size_v2 != size_v1
        st = await mgr.stats()
        assert st["used_bytes"] == size_v1, "account the file actually opened"
        # Evict m (load b into the freed slot), then cold-load m again:
        # the next load reads v2 and accounts its byte count.
        write_model(model_dir, "b")
        await mgr.infer("b", features())
        await mgr.infer("m", features())
        st = await mgr.stats()
        assert st["used_bytes"] == size_v2

    run(scenario())


# ------------------------------------------------- memory limit & eviction


def test_idle_model_is_evicted_lru(model_dir):
    write_model(model_dir, "a")
    size_b = write_model(model_dir, "b")
    limit = max(
        (model_dir / "a.npz").stat().st_size, size_b
    )  # room for exactly one
    mgr = ModelManager(model_dir, memory_limit_bytes=limit)

    async def scenario():
        await mgr.infer("a", features())
        await mgr.infer("b", features())  # evicts idle a
        st = await mgr.stats()
        assert [m["name"] for m in st["resident_models"]] == ["b"]
        assert st["used_bytes"] == size_b
        await mgr.infer("a", features())  # evicts b again
        st = await mgr.stats()
        assert [m["name"] for m in st["resident_models"]] == ["a"]

    run(scenario())


def test_busy_when_only_inflight_models_would_fit(model_dir, monkeypatch):
    size_a = write_model(model_dir, "a")
    size_b = write_model(model_dir, "b")
    mgr = ModelManager(model_dir, memory_limit_bytes=size_a + size_b - 1)

    release = threading.Event()
    orig_predict = LinearClassifier.predict

    def blocking_predict(self, feats):
        if self.labels[0].startswith("a_"):
            release.wait(timeout=10)
        return orig_predict(self, feats)

    monkeypatch.setattr(LinearClassifier, "predict", blocking_predict)

    async def scenario():
        t_a = asyncio.create_task(mgr.infer("a", features()))

        async def a_inflight():
            st = await mgr.stats()
            return any(
                m["name"] == "a" and m["inflight"] > 0
                for m in st["resident_models"]
            )

        assert await wait_for(a_inflight)
        # a is busy inferring -> cannot be evicted -> b does not fit.
        with pytest.raises(BusyError):
            await mgr.infer("b", features())
        release.set()
        await t_a

    run(scenario())


def test_loading_models_count_against_the_limit(model_dir, monkeypatch):
    size_a = write_model(model_dir, "a")
    size_b = write_model(model_dir, "b")
    write_model(model_dir, "c")
    # Room for exactly two models; all test files have equal size.
    mgr = ModelManager(model_dir, memory_limit_bytes=size_a + size_b)

    release = threading.Event()
    orig_predict = LinearClassifier.predict

    def blocking_predict(self, feats):
        if self.labels[0].startswith("a_"):
            release.wait(timeout=10)
        return orig_predict(self, feats)

    monkeypatch.setattr(LinearClassifier, "predict", blocking_predict)

    orig_load = LinearClassifier.from_npz

    def slow_load(source):
        if Path(source.name).stem == "b":
            time.sleep(0.3)
        return orig_load(source)

    monkeypatch.setattr(LinearClassifier, "from_npz", staticmethod(slow_load))

    async def scenario():
        t_a = asyncio.create_task(mgr.infer("a", features()))
        t_b = asyncio.create_task(mgr.infer("b", features()))

        async def b_reserved():
            return (await mgr.stats())["reserved_bytes"] == size_b

        assert await wait_for(b_reserved)
        # used(a) + reserved(b) already consumes the whole budget, and a is
        # in-flight (not evictable): c must be turned away as busy. If the
        # in-flight load were not accounted, c would fit exactly.
        with pytest.raises(BusyError):
            await mgr.infer("c", features())
        release.set()
        await asyncio.gather(t_a, t_b)

    run(scenario())


def test_model_larger_than_limit_is_busy(model_dir):
    size = write_model(model_dir, "a")
    mgr = ModelManager(model_dir, memory_limit_bytes=size - 1)
    with pytest.raises(BusyError):
        run(mgr.infer("a", features()))
