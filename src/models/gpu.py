"""
The GPU this process shares with the local LLM.

On a 6 GB card, Ollama's qwen2.5:7b (num_ctx 12288) takes ~4.5 GB and leaves
~1 GB for this process: the CUDA context, the embedder and the reranker in
half precision (~0.6 GB), and the activations of one forward pass. Two passes
at once ran out of memory: an embedding batch in one worker while another
worker reranked failed 12 of 34 sub-questions in the first S12 run. So
every model call on the GPU holds `gpu_lock`, and batches are small. Each
call takes a fraction of a second there, so the lock costs little.

Load order matters too. Ollama sizes a model to the GPU memory free when it
loads it: loaded after these models, qwen generated 16-18 tokens/s, against
23-25 when it loaded first and these models took what was left. So setup
loads the LLM first (Orchestrator.setup). If Ollama later unloads it (after
5 idle minutes by default; OLLAMA_KEEP_ALIVE changes that), it reloads into
what's left, and generates slower.

Half precision gives the same results here: the same top 5 for all 254
labelled sub-questions, for the reranker (evals/reranker_bench.py) and for
query embeddings against the full-precision corpus.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import TypeVar

T = TypeVar("T")

gpu_lock = threading.Lock()

# Small batches keep a pass's activations small; on a GPU they're no slower
# here (measured: 32 chunks embed in ~0.27 s at batch 16 or 32).
EMBED_BATCH = 16
RERANK_BATCH = 8


def resolve_device(setting: str) -> str:
    """Resolve "auto" to the GPU if there is one, else the CPU; keep anything else."""
    if setting != "auto":
        return setting
    try:
        import torch
    except ImportError:  # no ML stack (CI); a real model load would fail anyway
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


def on_gpu(device: str) -> bool:
    return device.startswith("cuda")


def model_kwargs(device: str) -> dict:
    """Loader arguments: half precision on a GPU."""
    if not on_gpu(device):
        return {}
    import torch

    return {"torch_dtype": torch.float16}


def run_on(device: str, fn: Callable[..., T], *args, **kwargs) -> T:
    """Call `fn`, one call at a time if `device` is the GPU."""
    if not on_gpu(device):
        return fn(*args, **kwargs)
    with gpu_lock:
        return fn(*args, **kwargs)
