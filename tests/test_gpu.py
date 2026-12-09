"""The shared-GPU rules: one model call at a time on the GPU, any number on the CPU."""

from __future__ import annotations

import sys
import threading
import time
import types

from src.models import gpu


def _max_concurrent(device: str) -> int:
    active = peak = 0
    lock = threading.Lock()

    def call():
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.05)
        with lock:
            active -= 1

    threads = [threading.Thread(target=gpu.run_on, args=(device, call)) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return peak


def test_gpu_calls_run_one_at_a_time():
    # Regression: an embedding batch and a rerank on the GPU at once ran out of
    # memory beside the LLM and failed 12 of 34 sub-questions.
    assert _max_concurrent("cuda") == 1
    assert _max_concurrent("cuda:0") == 1


def test_cpu_calls_are_not_serialised():
    assert _max_concurrent("cpu") > 1


def test_run_on_passes_arguments_and_returns_the_result():
    assert gpu.run_on("cuda", lambda a, b=0: a + b, 2, b=3) == 5


def test_auto_is_the_gpu_only_if_there_is_one(monkeypatch):
    for available, device in ((True, "cuda"), (False, "cpu")):
        cuda = types.SimpleNamespace(is_available=lambda a=available: a)
        monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda))
        assert gpu.resolve_device("auto") == device
    assert gpu.resolve_device("cpu") == "cpu"


def test_half_precision_only_on_the_gpu(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(float16="f16"))
    assert gpu.model_kwargs("cuda") == {"torch_dtype": "f16"}
    assert gpu.model_kwargs("cpu") == {}
