"""Interoperability helpers for external analysis packages."""

from __future__ import annotations

import numpy as np

from bootstrap_analysis.bootstrap import BootstrapData
from bootstrap_analysis.bootstrap import BootstrapResampler
from bootstrap_analysis.bootstrap import BootstrapRng


def from_pyerrors(
    observable,
    sample_set_id: str | None = None,
    *,
    bin_size: int = 1,
    n_bootstrap_samples: int = 500,
    rng: int | np.random.Generator = 1234,
    rng_engine: BootstrapRng | str = BootstrapRng.DEFAULT,
    correct_bias: bool = False,
    resampler: BootstrapResampler | None = None,
) -> BootstrapData:
    """Create ``BootstrapData`` from a pyerrors observable."""
    if sample_set_id is None:
        sample_set_id = _infer_sample_set_id(observable)
    samples = _pyerrors_samples(observable)
    return BootstrapData.from_samples(
        samples,
        sample_set_id,
        bin_size=bin_size,
        n_bootstrap_samples=n_bootstrap_samples,
        rng=rng,
        rng_engine=rng_engine,
        correct_bias=correct_bias,
        resampler=resampler,
    )


def _infer_sample_set_id(observable) -> str:
    sample_set_ids = {name.split("|")[0] for name in observable.names}
    if len(sample_set_ids) != 1:
        raise ValueError("sample_set_id must be specified for multi-ensemble data.")
    return next(iter(sample_set_ids))


def _pyerrors_samples(observable) -> np.ndarray:
    return np.concatenate(
        [
            np.asarray(observable.r_values[name]) + np.asarray(observable.deltas[name])
            for name in observable.names
        ]
    )
