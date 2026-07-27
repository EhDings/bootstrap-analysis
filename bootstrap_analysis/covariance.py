"""Covariance, correlation, and Cholesky helpers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum

import numpy as np
import scipy.linalg

from bootstrap_analysis.bootstrap import BootstrapData


class RegularizationMethod(Enum):
    """Supported symmetric-matrix regularization methods."""

    NONE = "none"
    SVD_CUT = "svd_cut"
    EIGENVALUE_FLOOR = "eigenvalue_floor"
    AVERAGE_SMALLEST = "average_smallest"


@dataclass(frozen=True)
class MatrixRegularization:
    """Configuration for symmetric positive-definite matrix regularization."""

    method: RegularizationMethod | str = RegularizationMethod.NONE
    threshold: float = 1.0e-12
    n_eigenvalues: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "method", RegularizationMethod(self.method))
        if self.threshold < 0.0:
            raise ValueError("regularization threshold must be non-negative.")
        if self.n_eigenvalues is not None and self.n_eigenvalues < 1:
            raise ValueError("n_eigenvalues must be positive or None.")


@dataclass(frozen=True)
class DataCovariance:
    """Covariance representation storing correlations and uncertainties."""

    correlation: np.ndarray
    uncertainties: np.ndarray

    def __init__(
        self,
        correlation: np.ndarray,
        uncertainties: np.ndarray,
    ) -> None:
        correlation_values = _normalize_correlation_diagonal(
            _validate_square_matrix(correlation)
        )
        uncertainty_values = _validate_uncertainties(uncertainties)
        if correlation_values.shape[0] != uncertainty_values.shape[0]:
            raise ValueError("uncertainties must match the correlation matrix size.")
        object.__setattr__(self, "correlation", correlation_values.copy())
        object.__setattr__(self, "uncertainties", uncertainty_values.copy())

    @classmethod
    def from_covariance(cls, covariance_values: np.ndarray) -> "DataCovariance":
        """Build from a covariance matrix."""
        correlation_values, uncertainties = _covariance_to_correlation(
            covariance_values
        )
        return cls(correlation_values, uncertainties)

    @classmethod
    def from_data(
        cls,
        data: list[BootstrapData] | tuple[BootstrapData, ...],
        *,
        block_labels: list[object] | tuple[object, ...] | None = None,
    ) -> "DataCovariance":
        """Compute scalar-data covariance and store its correlation form."""
        return cls.from_covariance(covariance_matrix(data, block_labels=block_labels))

    @property
    def n_data_points(self) -> int:
        return self.uncertainties.shape[0]

    def covariance_element(self, row: int, col: int) -> float:
        """Return one covariance matrix element."""
        return float(
            self.correlation[row, col]
            * self.uncertainties[row]
            * self.uncertainties[col]
        )

    def covariance_matrix(
        self,
        mask: np.ndarray | list[int] | tuple[int, ...] | None = None,
        *,
        regularization: MatrixRegularization | None = None,
    ) -> np.ndarray:
        """Return the full or masked covariance matrix."""
        correlation_values, uncertainties = self._selected_correlation_and_errors(mask)
        matrix = (
            correlation_values
            * uncertainties[:, np.newaxis]
            * uncertainties[np.newaxis, :]
        )
        return regularize_symmetric_matrix(matrix, regularization)

    def correlation_matrix(
        self,
        mask: np.ndarray | list[int] | tuple[int, ...] | None = None,
        *,
        regularization: MatrixRegularization | None = None,
    ) -> np.ndarray:
        """Return the full or masked correlation matrix."""
        correlation_values, _ = self._selected_correlation_and_errors(mask)
        return regularize_symmetric_matrix(correlation_values, regularization)

    def cholesky_covariance_matrix(
        self,
        mask: np.ndarray | list[int] | tuple[int, ...] | None = None,
        *,
        regularization: MatrixRegularization | None = None,
        condition_number_threshold: float = 1.0e13,
    ) -> np.ndarray:
        """Return the Cholesky factor of the full or masked covariance matrix."""
        return cholesky_covariance_matrix(
            self.covariance_matrix(mask),
            regularization=regularization,
            condition_number_threshold=condition_number_threshold,
        )

    def cholesky_correlation_matrix(
        self,
        mask: np.ndarray | list[int] | tuple[int, ...] | None = None,
        *,
        regularization: MatrixRegularization | None = None,
        condition_number_threshold: float = 1.0e13,
    ) -> np.ndarray:
        """Return the Cholesky factor of the full or masked correlation matrix."""
        return cholesky_correlation_matrix(
            self.correlation_matrix(mask),
            regularization=regularization,
            condition_number_threshold=condition_number_threshold,
        )

    def inverse_cholesky_covariance_matrix(
        self,
        mask: np.ndarray | list[int] | tuple[int, ...] | None = None,
        *,
        regularization: MatrixRegularization | None = None,
        condition_number_threshold: float = 1.0e13,
    ) -> np.ndarray:
        """Return the covariance whitening matrix for the full or masked data."""
        correlation_values, uncertainties = self._selected_correlation_and_errors(mask)
        return inverse_cholesky_covariance_matrix(
            correlation_values=correlation_values,
            uncertainties=uncertainties,
            regularization=regularization,
            condition_number_threshold=condition_number_threshold,
        )

    def inverse_cholesky_correlation_matrix(
        self,
        mask: np.ndarray | list[int] | tuple[int, ...] | None = None,
        *,
        regularization: MatrixRegularization | None = None,
        condition_number_threshold: float = 1.0e13,
    ) -> np.ndarray:
        """Return the inverse Cholesky factor of the full or masked correlation."""
        return inverse_cholesky_correlation_matrix(
            self.correlation_matrix(mask),
            regularization=regularization,
            condition_number_threshold=condition_number_threshold,
        )

    def _selected_correlation_and_errors(
        self,
        mask: np.ndarray | list[int] | tuple[int, ...] | None,
    ) -> tuple[np.ndarray, np.ndarray]:
        selected_indices = _normalize_selection(mask, self.n_data_points)
        if selected_indices is None:
            return self.correlation, self.uncertainties
        return (
            self.correlation[np.ix_(selected_indices, selected_indices)],
            self.uncertainties[selected_indices],
        )


def covariance(left: BootstrapData, right: BootstrapData) -> float | np.ndarray:
    """Return the bootstrap covariance of two scalar or array quantities."""
    if set(left.sample_set_ids).isdisjoint(right.sample_set_ids):
        output_shape = left.shape + right.shape
        return _to_scalar_if_possible(np.zeros(output_shape))
    _validate_pair(left, right)
    _validate_overlapping_bin_sizes(left, right)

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
    covariance_values: np.ndarray,
    *,
    regularization: MatrixRegularization | None = None,
    condition_number_threshold: float = 1.0e13,
) -> np.ndarray:
    """Return the Cholesky factor of a precomputed covariance matrix."""
    matrix = regularize_symmetric_matrix(covariance_values, regularization)
    _validate_positive_definite_candidate(matrix, condition_number_threshold)
    return np.linalg.cholesky(matrix)


def cholesky_correlation_matrix(
    correlation_values: np.ndarray,
    *,
    regularization: MatrixRegularization | None = None,
    condition_number_threshold: float = 1.0e13,
) -> np.ndarray:
    """Return the Cholesky factor of a precomputed correlation matrix."""
    matrix = regularize_symmetric_matrix(correlation_values, regularization)
    matrix = _normalize_correlation_diagonal(matrix)
    _validate_correlation_matrix(matrix, condition_number_threshold)
    return np.linalg.cholesky(matrix)


def cholesky_covariance_matrix_from_data(
    data: list[BootstrapData] | tuple[BootstrapData, ...],
    *,
    regularization: MatrixRegularization | None = None,
    condition_number_threshold: float = 1.0e13,
    block_labels: list[object] | tuple[object, ...] | None = None,
) -> np.ndarray:
    """Compute a covariance matrix from data and return its Cholesky factor."""
    matrix = covariance_matrix(data, block_labels=block_labels)
    return cholesky_covariance_matrix(
        matrix,
        regularization=regularization,
        condition_number_threshold=condition_number_threshold,
    )


def cholesky_correlation_matrix_from_data(
    data: list[BootstrapData] | tuple[BootstrapData, ...],
    *,
    regularization: MatrixRegularization | None = None,
    condition_number_threshold: float = 1.0e13,
    block_labels: list[object] | tuple[object, ...] | None = None,
) -> np.ndarray:
    """Compute a correlation matrix from data and return its Cholesky factor."""
    matrix = correlation_matrix(data, block_labels=block_labels)
    return cholesky_correlation_matrix(
        matrix,
        regularization=regularization,
        condition_number_threshold=condition_number_threshold,
    )


def inverse_cholesky_covariance_matrix(
    covariance_values: np.ndarray | None = None,
    *,
    correlation_values: np.ndarray | None = None,
    cholesky_covariance: np.ndarray | None = None,
    cholesky_correlation: np.ndarray | None = None,
    uncertainties: np.ndarray | None = None,
    regularization: MatrixRegularization | None = None,
    condition_number_threshold: float = 1.0e13,
) -> np.ndarray:
    """Return inverse Cholesky covariance whitening matrix."""
    if covariance_values is not None:
        _require_no_cholesky_inputs(
            correlation_values,
            cholesky_covariance,
            cholesky_correlation,
            uncertainties,
        )
        correlation_values, uncertainties = _covariance_to_correlation(
            covariance_values
        )
        cholesky_correlation = cholesky_correlation_matrix(
            correlation_values,
            regularization=regularization,
            condition_number_threshold=condition_number_threshold,
        )
        return _solve_covariance_whitening(cholesky_correlation, uncertainties)
    if correlation_values is not None:
        if cholesky_covariance is not None or cholesky_correlation is not None:
            raise ValueError(
                "correlation_values cannot be combined with Cholesky inputs."
            )
        uncertainties = _validate_uncertainties(uncertainties)
        cholesky_correlation = cholesky_correlation_matrix(
            correlation_values,
            regularization=regularization,
            condition_number_threshold=condition_number_threshold,
        )
        return _solve_covariance_whitening(cholesky_correlation, uncertainties)
    if cholesky_covariance is not None:
        if cholesky_correlation is not None or uncertainties is not None:
            raise ValueError(
                "cholesky_covariance cannot be combined with correlation inputs."
            )
        return _invert_lower_triangular(cholesky_covariance)
    if cholesky_correlation is not None:
        uncertainties = _validate_uncertainties(uncertainties)
        return _solve_covariance_whitening(cholesky_correlation, uncertainties)
    raise ValueError("Specify covariance_values or a Cholesky factor.")


def inverse_cholesky_correlation_matrix(
    correlation_values: np.ndarray | None = None,
    *,
    cholesky_correlation: np.ndarray | None = None,
    regularization: MatrixRegularization | None = None,
    condition_number_threshold: float = 1.0e13,
) -> np.ndarray:
    """Return inverse Cholesky correlation whitening matrix."""
    if correlation_values is not None:
        if cholesky_correlation is not None:
            raise ValueError(
                "Specify either correlation_values or cholesky_correlation, not both."
            )
        cholesky = cholesky_correlation_matrix(
            correlation_values,
            regularization=regularization,
            condition_number_threshold=condition_number_threshold,
        )
        return _invert_lower_triangular(cholesky)
    if cholesky_correlation is not None:
        return _invert_lower_triangular(cholesky_correlation)
    raise ValueError("Specify correlation_values or cholesky_correlation.")


def inverse_cholesky_covariance_matrix_from_data(
    data: list[BootstrapData] | tuple[BootstrapData, ...],
    *,
    regularization: MatrixRegularization | None = None,
    condition_number_threshold: float = 1.0e13,
    block_labels: list[object] | tuple[object, ...] | None = None,
) -> np.ndarray:
    """Compute data covariance and return its inverse Cholesky factor."""
    matrix = covariance_matrix(data, block_labels=block_labels)
    return inverse_cholesky_covariance_matrix(
        matrix,
        regularization=regularization,
        condition_number_threshold=condition_number_threshold,
    )


def inverse_cholesky_correlation_matrix_from_data(
    data: list[BootstrapData] | tuple[BootstrapData, ...],
    *,
    regularization: MatrixRegularization | None = None,
    condition_number_threshold: float = 1.0e13,
    block_labels: list[object] | tuple[object, ...] | None = None,
) -> np.ndarray:
    """Compute data correlation and return its inverse Cholesky factor."""
    matrix = correlation_matrix(data, block_labels=block_labels)
    return inverse_cholesky_correlation_matrix(
        matrix,
        regularization=regularization,
        condition_number_threshold=condition_number_threshold,
    )


def regularize_symmetric_matrix(
    matrix: np.ndarray,
    regularization: MatrixRegularization | None,
) -> np.ndarray:
    matrix = _validate_square_matrix(matrix)
    matrix = 0.5 * (matrix + matrix.T)
    if regularization is None or regularization.method == RegularizationMethod.NONE:
        return matrix

    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    max_eigenvalue = float(np.max(eigenvalues))
    if max_eigenvalue <= 0.0:
        raise ValueError("matrix has no positive eigenvalues.")

    minimum = regularization.threshold * max_eigenvalue
    if regularization.method in {
        RegularizationMethod.SVD_CUT,
        RegularizationMethod.EIGENVALUE_FLOOR,
    }:
        eigenvalues = np.maximum(eigenvalues, minimum)
    elif regularization.method == RegularizationMethod.AVERAGE_SMALLEST:
        n_eigenvalues = regularization.n_eigenvalues
        if n_eigenvalues is None:
            n_eigenvalues = max(1, matrix.shape[0] // 10)
        n_eigenvalues = min(n_eigenvalues, matrix.shape[0])
        average = float(np.mean(eigenvalues[:n_eigenvalues], dtype=float))
        eigenvalues[:n_eigenvalues] = max(average, minimum)

    regularized = (eigenvectors * eigenvalues) @ eigenvectors.T
    return 0.5 * (regularized + regularized.T)


def _require_no_cholesky_inputs(
    correlation_values: np.ndarray | None,
    cholesky_covariance: np.ndarray | None,
    cholesky_correlation: np.ndarray | None,
    uncertainties: np.ndarray | None,
) -> None:
    if correlation_values is not None:
        raise ValueError(
            "covariance_values cannot be combined with correlation_values."
        )
    if cholesky_covariance is not None:
        raise ValueError(
            "covariance_values cannot be combined with cholesky_covariance."
        )
    if cholesky_correlation is not None:
        raise ValueError(
            "covariance_values cannot be combined with cholesky_correlation."
        )
    if uncertainties is not None:
        raise ValueError("covariance_values cannot be combined with uncertainties.")


def _covariance_to_correlation(
    covariance_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    covariance_values = _validate_square_matrix(covariance_values)
    covariance_values = 0.5 * (covariance_values + covariance_values.T)
    variances = np.diag(covariance_values)
    if np.any(variances <= 0.0):
        raise ValueError("covariance matrix diagonal must be positive.")
    uncertainties = np.sqrt(variances)
    inverse_uncertainties = 1.0 / uncertainties
    correlation_values = (
        covariance_values
        * inverse_uncertainties[:, np.newaxis]
        * inverse_uncertainties[np.newaxis, :]
    )
    return correlation_values, uncertainties


def _solve_covariance_whitening(
    cholesky_correlation: np.ndarray,
    uncertainties: np.ndarray,
) -> np.ndarray:
    cholesky_correlation = _validate_square_matrix(cholesky_correlation)
    uncertainties = _validate_uncertainties(uncertainties)
    if cholesky_correlation.shape[0] != uncertainties.shape[0]:
        raise ValueError("uncertainties must match the Cholesky correlation size.")
    return scipy.linalg.solve_triangular(
        cholesky_correlation,
        np.diag(1.0 / uncertainties),
        lower=True,
    )


def _invert_lower_triangular(cholesky: np.ndarray) -> np.ndarray:
    cholesky = _validate_square_matrix(cholesky)
    return scipy.linalg.solve_triangular(
        cholesky,
        np.eye(cholesky.shape[0]),
        lower=True,
    )


def _validate_uncertainties(uncertainties: np.ndarray | None) -> np.ndarray:
    if uncertainties is None:
        raise ValueError("uncertainties are required with cholesky_correlation.")
    uncertainties = np.asarray(uncertainties, dtype=float)
    if uncertainties.ndim != 1:
        raise ValueError("uncertainties must be one-dimensional.")
    if np.any(uncertainties <= 0.0):
        raise ValueError("uncertainties must be positive.")
    if not np.all(np.isfinite(uncertainties)):
        raise ValueError("uncertainties must be finite.")
    return uncertainties


def _normalize_selection(
    selection: np.ndarray | list[int] | tuple[int, ...] | None,
    size: int,
) -> np.ndarray | None:
    if selection is None:
        return None
    indices = np.asarray(selection)
    if indices.ndim != 1:
        raise ValueError("mask must be one-dimensional.")
    if indices.dtype == bool:
        if indices.shape[0] != size:
            raise ValueError("boolean mask must match covariance size.")
        return np.flatnonzero(indices)
    if not np.issubdtype(indices.dtype, np.integer):
        raise TypeError("mask must contain integer indices or boolean values.")
    indices = indices.astype(int, copy=False)
    if np.any(indices < 0) or np.any(indices >= size):
        raise ValueError("mask indices are out of bounds.")
    return indices


def _normalize_correlation_diagonal(matrix: np.ndarray) -> np.ndarray:
    diagonal = np.diag(matrix)
    if np.any(diagonal <= 0.0):
        raise ValueError("correlation matrix diagonal must be positive.")
    inverse_sqrt_diagonal = 1.0 / np.sqrt(diagonal)
    normalized = (
        matrix
        * inverse_sqrt_diagonal[:, np.newaxis]
        * inverse_sqrt_diagonal[np.newaxis, :]
    )
    return 0.5 * (normalized + normalized.T)


def _validate_pair(left: BootstrapData, right: BootstrapData) -> None:
    if left.n_bootstrap_samples != right.n_bootstrap_samples:
        raise ValueError("bootstrap sample counts must agree.")


def _validate_overlapping_bin_sizes(left: BootstrapData, right: BootstrapData) -> None:
    left_bin_sizes = _bin_size_by_sample_set(left)
    right_bin_sizes = _bin_size_by_sample_set(right)
    for sample_set_id in set(left_bin_sizes) & set(right_bin_sizes):
        if left_bin_sizes[sample_set_id] != right_bin_sizes[sample_set_id]:
            raise ValueError("conflicting bin sizes for bootstrap covariance.")


def _bin_size_by_sample_set(value: BootstrapData) -> dict[str, int]:
    if isinstance(value.bin_size, Mapping):
        missing_ids = set(value.sample_set_ids) - set(value.bin_size)
        if missing_ids:
            raise ValueError("bin_size mapping must cover all sample sets.")
        return {
            sample_set_id: int(value.bin_size[sample_set_id])
            for sample_set_id in value.sample_set_ids
        }
    return {sample_set_id: value.bin_size for sample_set_id in value.sample_set_ids}


def _validate_scalar_data(
    data: list[BootstrapData] | tuple[BootstrapData, ...],
) -> None:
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
