"""Compare covariance whitening against correlation-preconditioned whitening.

The two constructions are mathematically equivalent for a covariance matrix
C = D R D, with D = diag(sigma):

    covariance path:      solve(cholesky(C), I)
    correlation path:     solve(cholesky(R), diag(1 / sigma))

The correlation path is the Jacobi-preconditioned form used by pyerrors and by
bootstrap_analysis.inverse_cholesky_covariance_matrix. This benchmark measures
runtime and numerical agreement for exponentially increasing uncertainties.
"""

from __future__ import annotations

import argparse

import numpy as np
import scipy.linalg

from benchmark_common import lower_triangular_relative_error, print_timing_table, repeat_timing


def main() -> None:
    args = parse_args()
    timings = []
    print("size,error_growth,cond_covariance,cond_correlation,relative_whitening_error")

    for size in args.sizes:
        covariance, correlation, uncertainties = make_covariance(
            size=size,
            error_growth=args.error_growth,
            correlation_length=args.correlation_length,
        )

        covariance_whitening = covariance_cholesky_whitening(covariance)
        correlation_whitening = correlation_cholesky_whitening(
            correlation,
            uncertainties,
        )
        relative_error = lower_triangular_relative_error(
            covariance_whitening,
            correlation_whitening,
        )
        print(
            f"{size},"
            f"{args.error_growth:.9g},"
            f"{np.linalg.cond(covariance):.9g},"
            f"{np.linalg.cond(correlation):.9g},"
            f"{relative_error:.9g}"
        )

        timing, _samples = repeat_timing(
            f"covariance_cholesky_inverse_n={size}",
            lambda: covariance_cholesky_whitening(covariance),
            repeats=args.repeats,
        )
        timings.append(timing)

        timing, _samples = repeat_timing(
            f"correlation_cholesky_triangular_solve_n={size}",
            lambda: correlation_cholesky_whitening(correlation, uncertainties),
            repeats=args.repeats,
        )
        timings.append(timing)

    print_timing_table(timings)


def make_covariance(
    *,
    size: int,
    error_growth: float,
    correlation_length: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    coordinates = np.arange(size, dtype=float)
    uncertainties = np.exp(error_growth * coordinates)
    distances = np.abs(coordinates[:, np.newaxis] - coordinates[np.newaxis, :])
    correlation = np.exp(-distances / correlation_length)
    covariance = correlation * uncertainties[:, np.newaxis] * uncertainties[np.newaxis, :]
    return covariance, correlation, uncertainties


def covariance_cholesky_whitening(covariance: np.ndarray) -> np.ndarray:
    cholesky = np.linalg.cholesky(covariance)
    return scipy.linalg.solve_triangular(
        cholesky,
        np.eye(cholesky.shape[0]),
        lower=True,
    )


def correlation_cholesky_whitening(
    correlation: np.ndarray,
    uncertainties: np.ndarray,
) -> np.ndarray:
    cholesky = np.linalg.cholesky(correlation)
    return scipy.linalg.solve_triangular(
        cholesky,
        np.diag(1.0 / uncertainties),
        lower=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[10, 20, 40, 80, 160])
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--error-growth", type=float, default=0.12)
    parser.add_argument("--correlation-length", type=float, default=2.5)
    return parser.parse_args()


if __name__ == "__main__":
    main()
