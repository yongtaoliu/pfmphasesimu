"""Array backend selection: numpy (CPU) or cupy (GPU)."""
import numpy as np


def get_backend(name="numpy"):
    """Return the array module for `name` ('numpy' or 'cupy')."""
    if name in (None, "numpy", "cpu"):
        return np
    if name in ("cupy", "gpu", "cuda"):
        try:
            import cupy
        except ImportError as exc:      # pragma: no cover
            raise ImportError(
                "backend='cupy' needs CuPy installed for your CUDA version "
                "(for example `pip install cupy-cuda12x`).") from exc
        return cupy
    raise ValueError(f"unknown backend '{name}' (use 'numpy' or 'cupy')")


def to_numpy(a):
    """Convert a backend array to a numpy array."""
    if isinstance(a, np.ndarray):
        return a
    get = getattr(a, "get", None)       # cupy arrays
    return get() if get is not None else np.asarray(a)
