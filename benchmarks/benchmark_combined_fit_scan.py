"""Benchmark pyerrors.least_squares against bootstrap_analysis.combined_fit_scan.

Run from a checkout without installing bootstrap-analysis:

    conda run -n pymc2 python benchmarks/benchmark_combined_fit_scan.py --max-ranges 20

The default range grid matches the QCD-correlator scan described in the issue:
two correlators, 20 time slices, independent fit-range scans, 2200 original
samples, 500 bootstrap samples, six fit parameters, and priors on two shared
parameters.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from collections.abc import Mapping

import numpy as np

from benchmark_common import (
    bootstrap_ansatz_a,
    bootstrap_ansatz_b,
    make_fit_ranges,
    make_raw_correlator_samples,
    print_timing_table,
    timed,
)

from bootstrap_analysis import (
    BootstrapData,
    BootstrapResampler,
    combined_fit_scan,
    covariance_matrix,
    inverse_cholesky_covariance_matrix,
)
from bootstrap_analysis import fits as bootstrap_fits


INITIAL_GUESS = np.array([0.29, 0.45, 1.0, 0.25, 1.0, 0.8], dtype=float)
TRUE_PARAMETERS = np.array([0.28, 0.55, 1.2, 0.32, 1.0, 0.72], dtype=float)
PRIORS = {0: "0.280(20)", 1: "0.55(10)"}


def main() -> None:
    args = parse_args()
    os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/bootstrap_analysis_mpl")
    os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/bootstrap_analysis_cache")
    Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    Path(os.environ["XDG_CACHE_HOME"]).mkdir(parents=True, exist_ok=True)

    coordinates = np.arange(1, args.n_time_slices + 1, dtype=float)
    rng = np.random.default_rng(args.seed)
    timings = []

    data_timing, raw_data = timed(
        "raw_sample_generation",
        lambda: make_raw_correlator_samples(
            n_original_samples=args.n_original_samples,
            coordinates=coordinates,
            true_parameters=TRUE_PARAMETERS,
            error_base=args.error_base,
            error_growth=args.error_growth,
            autocorrelation_length=args.autocorrelation_length,
            cross_correlation=args.cross_correlation,
            rng=rng,
        ),
    )
    timings.append(data_timing)
    raw_samples, _true_covariance = raw_data

    bootstrap_timing, bootstrap_data = timed(
        "bootstrap_data_preparation",
        lambda: make_bootstrap_data(
            raw_samples,
            coordinates,
            n_bootstrap_samples=args.n_bootstrap_samples,
            seed=args.bootstrap_seed,
        ),
    )
    timings.append(bootstrap_timing)

    pyerrors_import_timing, _ = timed("pyerrors_import", warm_pyerrors_imports)
    timings.append(pyerrors_import_timing)

    pyerrors_timing, pyerrors_data = timed(
        "pyerrors_obs_preparation",
        lambda: make_pyerrors_data(raw_samples, coordinates),
    )
    timings.append(pyerrors_timing)

    flat_bootstrap_data = [
        *bootstrap_data["corr_a"].values(),
        *bootstrap_data["corr_b"].values(),
    ]
    covariance_timing, full_covariance = timed(
        "bootstrap_covariance_matrix",
        lambda: covariance_matrix(flat_bootstrap_data),
    )
    timings.append(covariance_timing)

    fit_ranges = make_fit_ranges(t_max=args.n_time_slices, max_ranges=args.max_ranges)
    print(f"range_count={len(fit_ranges)}")
    print(f"n_original_samples={args.n_original_samples}")
    print(f"n_bootstrap_samples={args.n_bootstrap_samples}")
    print(f"n_time_slices={args.n_time_slices}")

    prep_timing, _ = timed(
        "bootstrap_scan_preparation_only",
        lambda: run_bootstrap_preparation_only(
            bootstrap_data,
            fit_ranges,
            full_covariance,
        ),
        count=len(fit_ranges),
    )
    timings.append(prep_timing)

    bootstrap_scan_timing, bootstrap_results = timed(
        "bootstrap_combined_fit_scan",
        lambda: run_bootstrap_scan(
            bootstrap_data,
            fit_ranges,
            full_covariance,
        ),
        count=len(fit_ranges),
    )
    timings.append(bootstrap_scan_timing)

    pyerrors_prep_timing, pyerrors_cholesky_by_range = timed(
        "pyerrors_range_preparation_only",
        lambda: prepare_pyerrors_ranges(
            pyerrors_data,
            fit_ranges,
            full_covariance,
            args.n_time_slices,
        ),
        count=len(fit_ranges),
    )
    timings.append(pyerrors_prep_timing)

    pyerrors_fit_timing, pyerrors_results = timed(
        "pyerrors_least_squares",
        lambda: run_pyerrors_scan(
            pyerrors_data,
            fit_ranges,
            pyerrors_cholesky_by_range,
        ),
        count=len(fit_ranges),
    )
    timings.append(pyerrors_fit_timing)

    print_summary(bootstrap_results, pyerrors_results)
    print_timing_table(timings)


def make_bootstrap_data(
    raw_samples: Mapping[str, np.ndarray],
    coordinates: np.ndarray,
    *,
    n_bootstrap_samples: int,
    seed: int,
) -> dict[str, dict[int, BootstrapData]]:
    n_original_samples = next(iter(raw_samples.values())).shape[0]
    resampler = BootstrapResampler(
        n_original_samples,
        n_bootstrap_samples=n_bootstrap_samples,
        rng=seed,
    )
    data = {"corr_a": {}, "corr_b": {}}
    for key in data:
        for column, coordinate in enumerate(coordinates):
            data[key][int(coordinate)] = BootstrapData.from_samples(
                raw_samples[key][:, column],
                sample_set_id="ensemble-a",
                resampler=resampler,
            )
    return data


def warm_pyerrors_imports() -> None:
    import autograd.numpy  # noqa: F401
    import pyerrors  # noqa: F401


def make_pyerrors_data(raw_samples: Mapping[str, np.ndarray], coordinates: np.ndarray):
    import pyerrors as pe

    x_values = {
        "corr_a": [int(coordinate) for coordinate in coordinates],
        "corr_b": [int(coordinate) for coordinate in coordinates],
    }
    y_values = {"corr_a": [], "corr_b": []}
    for key in y_values:
        for column in range(raw_samples[key].shape[1]):
            obs = pe.Obs([raw_samples[key][:, column]], ["ensemble-a"])
            obs.gamma_method(S=0)
            y_values[key].append(obs)
    return x_values, y_values


def run_bootstrap_preparation_only(
    data: Mapping[str, Mapping[int, BootstrapData]],
    fit_ranges,
    full_covariance: np.ndarray,
) -> float:
    checksum = 0.0
    for fit_range in fit_ranges:
        selected_data, selected_indices = bootstrap_fits._select_combined_data(
            data,
            fit_range,
        )
        coordinates = bootstrap_fits._combined_coordinates(selected_data)
        center_values = bootstrap_fits._combined_center_values(
            selected_data,
            sample_index=None,
        )
        flat_center_values = bootstrap_fits._flatten_mapping_values(center_values)
        selected_covariance = bootstrap_fits._selected_combined_covariance_matrix(
            data,
            selected_data,
            selected_indices,
            full_covariance,
        )
        inverse_cholesky = inverse_cholesky_covariance_matrix(selected_covariance)
        checksum += float(flat_center_values[0])
        checksum += float(inverse_cholesky[0, 0])
        checksum += sum(float(values[0]) for values in coordinates.values())
    return checksum


def run_bootstrap_scan(
    data: Mapping[str, Mapping[int, BootstrapData]],
    fit_ranges,
    full_covariance: np.ndarray,
):
    results = []
    for fit_range in fit_ranges:
        result = combined_fit_scan(
            data,
            {"corr_a": bootstrap_ansatz_a, "corr_b": bootstrap_ansatz_b},
            initial_guess=INITIAL_GUESS,
            correlated=True,
            fit_ranges=fit_range,
            priors=PRIORS,
            covariance=full_covariance,
        )
        results.append(result)
    return results


def prepare_pyerrors_ranges(
    pyerrors_data,
    fit_ranges,
    full_covariance: np.ndarray,
    n_time_slices: int,
):
    x_values, y_values = pyerrors_data
    prepared = []
    for fit_range in fit_ranges:
        x_selected, y_selected = select_pyerrors_range(x_values, y_values, fit_range)
        first_indices = [
            coordinate - 1
            for coordinate in x_selected["corr_a"]
        ]
        second_indices = [
            n_time_slices + coordinate - 1
            for coordinate in x_selected["corr_b"]
        ]
        selected_indices = np.asarray([*first_indices, *second_indices], dtype=int)
        selected_covariance = full_covariance[np.ix_(selected_indices, selected_indices)]
        inverse_cholesky = inverse_cholesky_covariance_matrix(selected_covariance)
        prepared.append((x_selected, y_selected, inverse_cholesky))
    return prepared


def run_pyerrors_scan(pyerrors_data, fit_ranges, prepared_ranges):
    import autograd.numpy as anp
    import pyerrors as pe

    def pyerrors_ansatz_a(parameters, coordinates):
        return pyerrors_model(parameters, coordinates, scale_index=4, anp_module=anp)

    def pyerrors_ansatz_b(parameters, coordinates):
        return pyerrors_model(parameters, coordinates, scale_index=5, anp_module=anp)

    results = []
    for x_selected, y_selected, inverse_cholesky in prepared_ranges:
        result = pe.least_squares(
            x_selected,
            y_selected,
            {"corr_a": pyerrors_ansatz_a, "corr_b": pyerrors_ansatz_b},
            priors=PRIORS,
            correlated_fit=True,
            inv_chol_cov_matrix=[inverse_cholesky, ["corr_a", "corr_b"]],
            initial_guess=INITIAL_GUESS,
            silent=True,
        )
        results.append(result)
    return results


def pyerrors_model(parameters, coordinates, *, scale_index: int, anp_module):
    coordinates = anp_module.asarray(coordinates)
    ground_energy = parameters[0]
    gap = parameters[1]
    ground_amplitude = parameters[2]
    excited_amplitude = parameters[3]
    scale = parameters[scale_index]
    excited_energy = ground_energy + gap
    return scale * (
        ground_amplitude * anp_module.exp(-ground_energy * coordinates)
        + excited_amplitude * anp_module.exp(-excited_energy * coordinates)
    )


def select_pyerrors_range(x_values, y_values, fit_range):
    selected_x = {}
    selected_y = {}
    for key in ["corr_a", "corr_b"]:
        lower = fit_range[key].lower
        upper = fit_range[key].upper
        selected_positions = [
            index
            for index, coordinate in enumerate(x_values[key])
            if lower <= coordinate <= upper
        ]
        selected_x[key] = [x_values[key][index] for index in selected_positions]
        selected_y[key] = [y_values[key][index] for index in selected_positions]
    return selected_x, selected_y


def print_summary(bootstrap_results, pyerrors_results) -> None:
    if not bootstrap_results or not pyerrors_results:
        return
    bootstrap_nfev = sum(result.scipy_result.nfev for result in bootstrap_results)
    pyerrors_nfev = sum(result.iterations for result in pyerrors_results)
    print(f"bootstrap_final_fit_nfev_sum={bootstrap_nfev}")
    print(f"pyerrors_final_fit_nfev_sum={pyerrors_nfev}")
    print(f"bootstrap_first_chi2={bootstrap_results[0].chi2:.12g}")
    print(f"pyerrors_first_chi2={pyerrors_results[0].chisquare:.12g}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-original-samples", type=int, default=2200)
    parser.add_argument("--n-bootstrap-samples", type=int, default=500)
    parser.add_argument("--n-time-slices", type=int, default=20)
    parser.add_argument("--max-ranges", type=int, default=None)
    parser.add_argument("--seed", type=int, default=20260727)
    parser.add_argument("--bootstrap-seed", type=int, default=1234)
    parser.add_argument("--error-base", type=float, default=0.006)
    parser.add_argument("--error-growth", type=float, default=0.11)
    parser.add_argument("--autocorrelation-length", type=float, default=2.5)
    parser.add_argument("--cross-correlation", type=float, default=0.35)
    return parser.parse_args()


if __name__ == "__main__":
    main()
