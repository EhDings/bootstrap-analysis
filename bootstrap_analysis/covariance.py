"""Covariance, correlation, and Cholesky helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import scipy.linalg

from bootstrap_analysis.bootstrap import BootstrapData


RegularizationMethod = Literal["none", "svd_cut", "eigenvalue_floor", "average_smallest"]


@dataclass(frozen=True)
class MatrixRegularization:
    """Configuration for symmetric positive-definite matrix regularization."""

    method: RegularizationMethod = "none"
    threshold: float = 1.0e-12
    n_eigenvalues: int | None = None

    def __post_init__(self) -> None:
        if self.method not in {"none", "svd_cut", "eigenvalue_floor", "average_smallest"}:
            raise ValueError(f"Unknown regularization method: {self.method!r}.")
        if self.threshold < 0.0:
            raise ValueError("regularization threshold must be non-negative.")
        if self.n_eigenvalues is not None and self.n_eigenvalues < 1:
            raise ValueError("n_eigenvalues must be positive or None.")


def covariance(left: BootstrapData, right: BootstrapData) -> float | np.ndarray:
    """Return the bootstrap covariance of two scalar or array quantities."""
    if set(left.sample_set_ids).isdisjoint(right.sample_set_ids):
        output_shape = left.shape + right.shape
        return _to_scalar_if_possible(np.zeros(output_shape))
    _validate_pair(left, right)

    left_samples = left.bootstrap_samples - np.asarray(left.mean)
    right_samples = right.bootstrap_samples - np.asarray(right.mean)
    output = np.tensordot(left_samples, right_samples, axes=(0, 0))
    output = output / (left.n_bootstrap_samples - 1)
    return _to_scalar_if_possible(output)


def covariance_matrix(
    data: list[BootstrapData] | tuple[BootstrapData, ...],
    *,
    regularization: MatrixRegularization | None = None,
    block_labels: list[object] | tuple[object, ...] | None = None,
) -> np.ndarray:
    """Compute the scalar-data covariance matrix."""
    _validate_scalar_data(data)
    _validate_block_labels(data, block_labels)

    matrix = np.zeros((len(data), len(data)), dtype=float)
    for row, left in enumerate(data):
        for col, right in enumerate(data[: row + 1]):
            if block_labels is not None and block_labels[row] != block_labels[col]:
                value = 0.0
            else:
                value = float(covariance(left, right))
            matrix[row, col] = value
            matrix[col, row] = value
    return regularize_symmetric_matrix(matrix, regularization)


def correlation_matrix(
    data: list[BootstrapData] | tuple[BootstrapData, ...],
    *,
    regularization: MatrixRegularization | None = None,
    block_labels: list[object] | tuple[object, ...] | None = None,
) -> np.ndarray:
    """Compute the scalar-data correlation matrix."""
    covariance_values = covariance_matrix(data, block_labels=block_labels)
    uncertainties = np.sqrt(np.diag(covariance_values))
    if np.any(uncertainties <= 0.0):
        raise ValueError("all variances must be positive for a correlation matrix.")

    inverse_uncertainties = 1.0 / uncertainties
    matrix = (
        covariance_values
        * inverse_uncertainties[:, np.newaxis]
        * inverse_uncertainties[np.newaxis, :]
    )
    return regularize_symmetric_matrix(matrix, regularization)


def cholesky_covariance_matrix(
    data: list[BootstrapData] | tuple[BootstrapData, ...],
    *,
    regularization: MatrixRegularization | None = None,
    condition_number_threshold: float = 1.0e13,
    block_labels: list[object] | tuple[object, ...] | None = None,
) -> np.ndarray:
    matrix = covariance_matrix(
        data,
        regularization=regularization,
        block_labels=block_labels,
    )
    _validate_positive_definite_candidate(matrix, condition_number_threshold)
    return np.linalg.cholesky(matrix)


def cholesky_correlation_matrix(
    data: list[BootstrapData] | tuple[BootstrapData, ...],
    *,
    regularization: MatrixRegularization | None = None,
    condition_number_threshold: float = 1.0e13,
    block_labels: list[object] | tuple[object, ...] | None = None,
) -> np.ndarray:
    matrix = correlation_matrix(
        data,
        regularization=regularization,
        block_labels=block_labels,
    )
    _validate_correlation_matrix(matrix, condition_number_threshold)
    return np.linalg.cholesky(matrix)


def inverse_cholesky_covariance_matrix(
    data: list[BootstrapData] | tuple[BootstrapData, ...],
    *,
    regularization: MatrixRegularization | None = None,
    condition_number_threshold: float = 1.0e13,
    block_labels: list[object] | tuple[object, ...] | None = None,
) -> np.ndarray:
    cholesky = cholesky_covariance_matrix(
        data,
        regularization=regularization,
        condition_number_threshold=condition_number_threshold,
        block_labels=block_labels,
    )
    return scipy.linalg.solve_triangular(
        cholesky,
        np.eye(cholesky.shape[0]),
        lower=True,
    )


def inverse_cholesky_correlation_matrix(
    data: list[BootstrapData] | tuple[BootstrapData, ...],
    *,
    regularization: MatrixRegularization | None = None,
    condition_number_threshold: float = 1.0e13,
    block_labels: list[object] | tuple[object, ...] | None = None,
) -> np.ndarray:
    cholesky = cholesky_correlation_matrix(
        data,
        regularization=regularization,
        condition_number_threshold=condition_number_threshold,
        block_labels=block_labels,
    )
    return scipy.linalg.solve_triangular(
        cholesky,
        np.eye(cholesky.shape[0]),
        lower=True,
    )


def regularize_symmetric_matrix(
    matrix: np.ndarray,
    regularization: MatrixRegularization | None,
) -> np.ndarray:
    matrix = _validate_square_matrix(matrix)
    matrix = 0.5 * (matrix + matrix.T)
    if regularization is None or regularization.method == "none":
        return matrix

    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    max_eigenvalue = float(np.max(eigenvalues))
    if max_eigenvalue <= 0.0:
        raise ValueError("matrix has no positive eigenvalues.")

    minimum = regularization.threshold * max_eigenvalue
    if regularization.method in {"svd_cut", "eigenvalue_floor"}:
        eigenvalues = np.maximum(eigenvalues, minimum)
    elif regularization.method == "average_smallest":
        n_eigenvalues = regularization.n_eigenvalues
        if n_eigenvalues is None:
            n_eigenvalues = max(1, matrix.shape[0] // 10)
        n_eigenvalues = min(n_eigenvalues, matrix.shape[0])
        average = float(np.mean(eigenvalues[:n_eigenvalues]))
        eigenvalues[:n_eigenvalues] = max(average, minimum)

    regularized = (eigenvectors * eigenvalues) @ eigenvectors.T
    return 0.5 * (regularized + regularized.T)


def _validate_pair(left: BootstrapData, right: BootstrapData) -> None:
    if left.n_bootstrap_samples != right.n_bootstrap_samples:
        raise ValueError("bootstrap sample counts must agree.")


def _validate_scalar_data(data: list[BootstrapData] | tuple[BootstrapData, ...]) -> None:
    if not data:
        raise ValueError("data must not be empty.")
    if not all(isinstance(value, BootstrapData) for value in data):
        raise TypeError("all data entries must be BootstrapData.")
    if any(value.shape != () for value in data):
        raise ValueError("matrix functions require scalar BootstrapData entries.")


def _validate_block_labels(
    data: list[BootstrapData] | tuple[BootstrapData, ...],
    block_labels: list[object] | tuple[object, ...] | None,
) -> None:
    if block_labels is not None and len(block_labels) != len(data):
        raise ValueError("block_labels must have the same length as data.")


def _validate_square_matrix(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("matrix must be square.")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("matrix must be finite.")
    return matrix


def _validate_positive_definite_candidate(
    matrix: np.ndarray,
    condition_number_threshold: float,
) -> None:
    if condition_number_threshold <= 1.0:
        raise ValueError("condition_number_threshold must be larger than one.")
    condition_number = np.linalg.cond(matrix)
    if condition_number > condition_number_threshold:
        smallest_eigenvalue = np.linalg.eigvalsh(matrix)[0]
        raise ValueError(
            "matrix condition number is too large: "
            f"{condition_number:.8e}; smallest eigenvalue: {smallest_eigenvalue:.8e}."
        )


def _validate_correlation_matrix(
    matrix: np.ndarray,
    condition_number_threshold: float,
) -> None:
    if not np.allclose(np.diag(matrix), 1.0, atol=1.0e-10, rtol=0.0):
        raise ValueError("correlation matrix diagonal must be one.")
    if np.any(np.abs(matrix) > 1.0 + 1.0e-10):
        raise ValueError("correlation matrix entries must lie in [-1, 1].")
    _validate_positive_definite_candidate(matrix, condition_number_threshold)


def _to_scalar_if_possible(value):
    value = np.asarray(value)
    if value.shape == ():
        return value.item()
    return value
