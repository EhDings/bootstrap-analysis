"""Binning utilities."""

from __future__ import annotations

import numpy as np


def bin_samples(
    samples: np.ndarray,
    bin_size: int = 1,
    *,
    axis: int = 0,
    discard_remainder: bool = True,
) -> np.ndarray:
    """Average adjacent samples along an axis."""
    samples = np.asarray(samples, dtype=float)
    if samples.ndim == 0:
        raise ValueError("samples must have at least one axis.")
    if not isinstance(bin_size, int):
        raise TypeError("bin_size must be an integer.")
    if bin_size < 1:
        raise ValueError("bin_size must be positive.")
    if not np.all(np.isfinite(samples)):
        raise ValueError("samples must be finite.")

    samples = np.moveaxis(samples, axis, 0)
    n_bins, remainder = divmod(samples.shape[0], bin_size)
    if remainder and not discard_remainder:
        raise ValueError("sample count is not divisible by bin_size.")
    if n_bins < 1:
        raise ValueError("bin_size is larger than the number of samples.")

    usable_samples = samples[: n_bins * bin_size]
    binned = usable_samples.reshape(n_bins, bin_size, *samples.shape[1:]).mean(axis=1)
    return np.moveaxis(binned, 0, axis)
