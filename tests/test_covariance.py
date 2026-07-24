import numpy as np
import pytest

from bootstrap_analysis import (
    BootstrapData,
    MatrixRegularization,
    RegularizationMethod,
    cholesky_covariance_matrix,
    cholesky_covariance_matrix_from_data,
    covariance,
    correlation_matrix,
    covariance_matrix,
    inverse_cholesky_correlation_matrix,
    inverse_cholesky_covariance_matrix,
)


def test_covariance_and_correlation_matrices() -> None:
    first = BootstrapData(1.0, np.array([0.8, 1.0, 1.2, 1.0]), 1, "ensemble-a")
    second = BootstrapData(2.0, np.array([1.8, 2.0, 2.2, 2.0]), 1, "ensemble-a")
    third = BootstrapData(3.0, np.array([2.7, 3.0, 3.3, 3.0]), 1, "ensemble-b")

    covariance_values = covariance_matrix([first, second, third])
    correlation_values = correlation_matrix([first, second, third])

    assert covariance_values[0, 1] > 0.0
    assert covariance_values[0, 2] == 0.0
    assert np.allclose(np.diag(correlation_values), 1.0)
    assert correlation_values[0, 2] == 0.0


def test_covariance_rejects_conflicting_bin_sizes_for_same_sample_set() -> None:
    left = BootstrapData(1.0, np.array([0.8, 1.0, 1.2, 1.0]), 2, "ensemble-a")
    right = BootstrapData(2.0, np.array([1.8, 2.0, 2.2, 2.0]), 3, "ensemble-a")

    with pytest.raises(ValueError, match="conflicting bin sizes"):
        covariance(left, right)


def test_covariance_allows_distinct_sample_sets_with_different_bin_sizes() -> None:
    left = BootstrapData(1.0, np.array([0.8, 1.0, 1.2, 1.0]), 2, "ensemble-a")
    right = BootstrapData(2.0, np.array([1.8, 2.0, 2.2, 2.0]), 3, "ensemble-b")

    assert covariance(left, right) == 0.0


def test_covariance_matrix_rejects_conflicting_bin_sizes_for_same_sample_set() -> None:
    first = BootstrapData(1.0, np.array([0.8, 1.0, 1.2, 1.0]), 2, "ensemble-a")
    second = BootstrapData(2.0, np.array([1.8, 2.0, 2.2, 2.0]), 3, "ensemble-a")

    with pytest.raises(ValueError, match="conflicting bin sizes"):
        covariance_matrix([first, second])


def test_block_labels_set_cross_block_covariance_to_zero() -> None:
    first = BootstrapData(1.0, np.array([0.8, 1.0, 1.2, 1.0]), 1, "ensemble-a")
    second = BootstrapData(2.0, np.array([1.8, 2.0, 2.2, 2.0]), 1, "ensemble-a")

    covariance_values = covariance_matrix([first, second], block_labels=["x", "y"])

    assert covariance_values[0, 1] == 0.0


def test_regularized_cholesky_for_singular_covariance() -> None:
    first = BootstrapData(1.0, np.array([0.8, 1.0, 1.2, 1.0]), 1, "ensemble-a")
    second = BootstrapData(2.0, np.array([1.6, 2.0, 2.4, 2.0]), 1, "ensemble-a")
    regularization = MatrixRegularization(
        method=RegularizationMethod.EIGENVALUE_FLOOR,
        threshold=1.0e-6,
    )
    covariance_values = covariance_matrix([first, second])

    cholesky = cholesky_covariance_matrix(
        covariance_values,
        regularization=regularization,
    )
    inverse_cholesky = inverse_cholesky_covariance_matrix(
        covariance_values,
        regularization=regularization,
    )
    data_cholesky = cholesky_covariance_matrix_from_data(
        [first, second],
        regularization=regularization,
    )

    assert cholesky.shape == (2, 2)
    assert data_cholesky.shape == (2, 2)
    assert inverse_cholesky.shape == (2, 2)


def test_inverse_cholesky_covariance_from_correlation_factor() -> None:
    correlation_values = np.array([[1.0, 0.25], [0.25, 1.0]])
    uncertainties = np.array([0.1, 0.2])
    cholesky_correlation = np.linalg.cholesky(correlation_values)

    inverse_from_correlation = inverse_cholesky_covariance_matrix(
        cholesky_correlation=cholesky_correlation,
        uncertainties=uncertainties,
    )
    covariance_values = (
        np.diag(uncertainties) @ correlation_values @ np.diag(uncertainties)
    )
    inverse_from_covariance = inverse_cholesky_covariance_matrix(covariance_values)
    inverse_correlation = inverse_cholesky_correlation_matrix(correlation_values)

    assert np.allclose(inverse_from_correlation, inverse_from_covariance)
    assert inverse_correlation.shape == (2, 2)


def test_inverse_cholesky_covariance_uses_correlation_whitening_formula() -> None:
    covariance_values = np.array([[4.0, 1.2], [1.2, 9.0]])
    uncertainties = np.sqrt(np.diag(covariance_values))
    correlation_values = (
        covariance_values
        / uncertainties[:, np.newaxis]
        / uncertainties[np.newaxis, :]
    )
    cholesky_correlation = np.linalg.cholesky(correlation_values)
    expected = np.linalg.solve(
        cholesky_correlation,
        np.diag(1.0 / uncertainties),
    )

    actual = inverse_cholesky_covariance_matrix(covariance_values)

    assert np.allclose(actual, expected)
