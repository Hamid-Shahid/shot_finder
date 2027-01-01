"""Shared helpers for models that run through ONNX Runtime (small, no PyTorch needed)."""

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download

from ..config import get_settings

CPU_THREADS = 8


def fetch(repo: str, filename: str) -> str:
    """Path to a model file. Downloads it the first time, then uses the saved copy."""
    cache = str(get_settings().models_dir)
    try:
        return hf_hub_download(repo, filename, cache_dir=cache, local_files_only=True)
    except FileNotFoundError:
        return hf_hub_download(repo, filename, cache_dir=cache)


def session(repo: str, filename: str) -> ort.InferenceSession:
    options = ort.SessionOptions()
    options.intra_op_num_threads = CPU_THREADS
    options.log_severity_level = 3  # Only errors. Some models give thousands of warnings.
    # Without this, memory grows to fit the largest batch and is never given back.
    options.enable_cpu_mem_arena = False
    return ort.InferenceSession(fetch(repo, filename), options, providers=["CPUExecutionProvider"])


def normalize(vectors: np.ndarray) -> np.ndarray:
    return (vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)).astype(np.float32)
