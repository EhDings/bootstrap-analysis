"""Shared helpers for bootstrap-analysis benchmark scripts."""

from __future__ import annotations

import gc
import statistics
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@dataclass(frozen=True)
class Timing:
    label: str
    seconds: float
    count: int = 1

    @property
    def seconds_per_item(self) -> float:
        return self.seconds / self.count


def timed(label: str, func: Callable[[], object], *, count: int = 1) -> tuple[Timing, object]:
    start = time.perf_counter()
    value = func()
    return Timing(label, time.perf_counter() - start, count), value


def repeat_timing(
    label: str,
    func: Callable[[], object],
    *,
    repeats: int,
    count: int = 1,
    disable_gc: bool = True,
) -> tuple[Timing, list[float]]:
    previous_gc_state = gc.isenabled()
    samples = []
    try:
        if disable_gc:
            gc.disable()
        for _ in range(repeats):
            start = time.perf_counter()
            func()
            samples.append(time.perf_counter() - start)
    finally:
        if previous_gc_state:
            gc.enable()
    return Timing(label, statistics.median(samples), count), samples


def print_timing_table(timings: Iterable[Timing]) -> None:
    print()
    print("label,total_seconds,seconds_per_item,count")
    for timing in timings:
        print(
            f"{timing.label},"
            f"{timing.seconds:.9g},"
            f"{timing.seconds_per_item:.9g},"
            f"{timing.count}"
        )


def exp_decay_correlator(parameters: np.ndarray, coordinates: np.ndarray, scale_index: int) -> np.ndarray:
    """Two-state positive correlator with four shared and one local parameter."""
    ground_energy, gap, ground_amplitude, excited_amplitude, scale_a, scale_b = parameters
    scale = parameters[scale_index]
    excited_energy = ground_energy + gap
    return scale * (
        ground_amplitude * np.exp(-ground_energy * coordinates)
        + excited_amplitude * np.exp(-excited_energy * coordinates)
    )


def bootstrap_ansatz_a(parameters, coordinates):
    return exp_decay_correlator(np.asarray(parameters, dtype=float), np.asarray(coordinates), 4)


def bootstrap_ansatz_b(parameters, coordinates):
    return exp_decay_correlator(np.asarray(parameters, dtype=float), np.asarray(coordinates), 5)


def make_fit_ranges(
    *,
    first_t_min_min: int = 6,
    first_t_min_max: int = 12,
    second_t_min_min: int = 3,
    second_t_min_max: int = 12,
    minimum_width: int = 7,
    t_max: int = 20,
    max_ranges: int | None = None,
) -> list[dict[str, object]]:
    from bootstrap_analysis import FitRange

    first_ranges = [
        FitRange(t_min, upper)
        for t_min in range(first_t_min_min, first_t_min_max + 1)
        for upper in range(t_min + minimum_width, t_max + 1)
    ]
    second_ranges = [
        FitRange(t_min, upper)
        for t_min in range(second_t_min_min, second_t_min_max + 1)
        for upper in range(t_min + minimum_width, t_max + 1)
    ]
    ranges = [
        {"corr_a": first_range, "corr_b": second_range}
        for first_range in first_ranges
        for second_range in second_ranges
    ]
    if max_ranges is not None:
        return ranges[:max_ranges]
    return ranges


def make_raw_correlator_samples(
    *,
    n_original_samples: int,
    coordinates: np.ndarray,
    true_parameters: np.ndarray,
    error_base: float,
    error_growth: float,
    autocorrelation_length: float,
    cross_correlation: float,
    rng: np.random.Generator,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    means_a = bootstrap_ansatz_a(true_parameters, coordinates)
    means_b = bootstrap_ansatz_b(true_parameters, coordinates)
    means = np.concatenate([means_a, means_b])

    relative_errors = error_base * np.exp(error_growth * (coordinates - coordinates[0]))
    sigmas_a = np.maximum(np.abs(means_a) * relative_errors, 1.0e-8)
    sigmas_b = np.maximum(np.abs(means_b) * relative_errors * 1.15, 1.0e-8)
    sigmas = np.concatenate([sigmas_a, sigmas_b])

    t_distance = np.abs(coordinates[:, np.newaxis] - coordinates[np.newaxis, :])
    time_correlation = np.exp(-t_distance / autocorrelation_length)
    top = np.concatenate([time_correlation, cross_correlation * time_correlation], axis=1)
    bottom = np.concatenate([cross_correlation * time_correlation, time_correlation], axis=1)
    correlation = np.concatenate([top, bottom], axis=0)
    covariance = correlation * sigmas[:, np.newaxis] * sigmas[np.newaxis, :]
    cholesky = np.linalg.cholesky(covariance)
    normal_samples = rng.normal(size=(n_original_samples, covariance.shape[0]))
    samples = means + normal_samples @ cholesky.T

    n_times = coordinates.size
    return {
        "corr_a": samples[:, :n_times],
        "corr_b": samples[:, n_times:],
    }, covariance


def lower_triangular_relative_error(left: np.ndarray, right: np.ndarray) -> float:
    denominator = max(np.linalg.norm(left), np.linalg.norm(right), 1.0)
    return float(np.linalg.norm(left - right) / denominator)
