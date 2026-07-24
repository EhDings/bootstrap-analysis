"""Diagnostics and scan helpers for bootstrap analysis workflows."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from bootstrap_analysis.bootstrap import BootstrapData
from bootstrap_analysis.covariance import correlation_matrix, covariance_matrix
from bootstrap_analysis.fits import FitRange, FitScanResult, fit_scan
from bootstrap_analysis.residuals import Ansatz


@dataclass(frozen=True)
class CovarianceDiagnostics:
    eigenvalues: np.ndarray
    condition_number: float
    rank: int
    is_symmetric: bool
    is_positive_definite: bool

    @property
    def smallest_eigenvalue(self) -> float:
        return float(self.eigenvalues[0])

    @property
    def largest_eigenvalue(self) -> float:
        return float(self.eigenvalues[-1])


def covariance_diagnostics(matrix: np.ndarray) -> CovarianceDiagnostics:
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("matrix must be square.")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("matrix must be finite.")
    is_symmetric = bool(np.allclose(matrix, matrix.T))
    eigenvalues = np.linalg.eigvalsh(0.5 * (matrix + matrix.T))
    return CovarianceDiagnostics(
        eigenvalues=eigenvalues,
        condition_number=float(np.linalg.cond(matrix)),
        rank=int(np.linalg.matrix_rank(matrix)),
        is_symmetric=is_symmetric,
        is_positive_definite=bool(np.all(eigenvalues > 0.0)),
    )


def fit_parameter_covariance_matrix(
    fit_parameters: Mapping[int, BootstrapData],
) -> np.ndarray:
    return covariance_matrix(_ordered_parameter_values(fit_parameters))


def fit_parameter_correlation_matrix(
    fit_parameters: Mapping[int, BootstrapData],
) -> np.ndarray:
    return correlation_matrix(_ordered_parameter_values(fit_parameters))


def bin_size_scan(
    samples: np.ndarray,
    sample_set_id: str,
    bin_sizes: Sequence[int],
    *,
    n_bootstrap_samples: int = 500,
    rng: int | np.random.Generator = 1234,
) -> dict[int, BootstrapData]:
    return {
        bin_size: BootstrapData.from_samples(
            samples,
            sample_set_id,
            bin_size=bin_size,
            n_bootstrap_samples=n_bootstrap_samples,
            rng=rng,
        )
        for bin_size in bin_sizes
    }


def fit_range_scan(
    data: Mapping[float | int, BootstrapData],
    ansatz: Ansatz,
    fit_ranges: Sequence[FitRange],
    **fit_options,
) -> list[FitScanResult]:
    return [
        fit_scan(data, ansatz, fit_range=fit_range, **fit_options)
        for fit_range in fit_ranges
    ]


def _ordered_parameter_values(
    fit_parameters: Mapping[int, BootstrapData],
) -> list[BootstrapData]:
    return [fit_parameters[index] for index in sorted(fit_parameters)]
