import numpy as np

from bootstrap_analysis import (
    BootstrapData,
    MatrixRegularization,
    cholesky_covariance_matrix,
    correlation_matrix,
    covariance_matrix,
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


def test_block_labels_set_cross_block_covariance_to_zero() -> None:
    first = BootstrapData(1.0, np.array([0.8, 1.0, 1.2, 1.0]), 1, "ensemble-a")
    second = BootstrapData(2.0, np.array([1.8, 2.0, 2.2, 2.0]), 1, "ensemble-a")

    covariance_values = covariance_matrix([first, second], block_labels=["x", "y"])

    assert covariance_values[0, 1] == 0.0


def test_regularized_cholesky_for_singular_covariance() -> None:
    first = BootstrapData(1.0, np.array([0.8, 1.0, 1.2, 1.0]), 1, "ensemble-a")
    second = BootstrapData(2.0, np.array([1.6, 2.0, 2.4, 2.0]), 1, "ensemble-a")
    regularization = MatrixRegularization(method="eigenvalue_floor", threshold=1.0e-6)

    cholesky = cholesky_covariance_matrix([first, second], regularization=regularization)
    inverse_cholesky = inverse_cholesky_covariance_matrix(
        [first, second],
        regularization=regularization,
    )

    assert cholesky.shape == (2, 2)
    assert inverse_cholesky.shape == (2, 2)
