"""
backend.py — Pick the array library: cupy on a working CUDA device, else numpy.

Set NN_BACKEND=numpy or NN_BACKEND=cupy (or pass the name) to force one.
"""

import os

import numpy as np


def get_backend(name: str | None = None):
    """Returns the numpy or cupy module. Asking for cupy by name fails loudly."""
    name = name or os.environ.get("NN_BACKEND")
    if name == "numpy":
        return np
    if name not in (None, "cupy"):
        raise ValueError(f"unknown backend '{name}'")
    try:
        import cupy

        # Importing works without a usable GPU, so run a real matrix product
        float((cupy.ones((2, 2)) @ cupy.ones((2, 2))).sum())
    except Exception:
        if name == "cupy":
            raise
        return np
    return cupy


def asnumpy(array) -> np.ndarray:
    """Copies a cupy array back to the host; numpy arrays pass through."""
    return array.get() if hasattr(array, "get") else np.asarray(array)


xp = get_backend()
