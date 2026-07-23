"""Least-squares fitting helpers and fit-result containers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.optimize

from bootstrap_analysis.bootstrap import BootstrapData
from bootstrap_analysis.covariance import MatrixRegularization
from bootstrap_analysis.covariance import covariance_matrix
from bootstrap_analysis.covariance import inverse_cholesky_covariance_matrix
from bootstrap_analysis.priors import GaussianPriors
from bootstrap_analysis.residuals import (
    Ansatz,
    Chi2,
    CorrelatedChi2Residuals,
    UncorrelatedChi2Residuals,
)


@dataclass(frozen=True)
class FitRange:
    lower: float | int
    upper: float | int

    def contains(self, value: float | int) -> bool:
        return self.lower <= value <= self.upper


@dataclass(frozen=True)
class FitScanResult:
    """Fit result for central values without storing fitted data points."""

    parameters: np.ndarray
    scipy_result: scipy.optimize.OptimizeResult
    chi2: float
    n_degrees_of_freedom: int
    ansatz: Ansatz
    fit_range: FitRange
    correlated: bool
    parameter_labels: Mapping[int, object] | None = None
    priors: GaussianPriors | None = None
    regularization: MatrixRegularization | None = None
    condition_number_threshold: float = 1.0e13
    covariance: np.ndarray | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "parameters", np.asarray(self.parameters, dtype=float))

    @property
    def reduced_chi2(self) -> float:
        return self.chi2 / self.n_degrees_of_freedom

    @property
    def n_parameters(self) -> int:
        return self.parameters.shape[0]

    def __len__(self) -> int:
        return self.n_parameters

    def __iter__(self):
        return iter(self.parameters)

    def __getitem__(self, key: int | object) -> float:
        return float(self.parameters[_parameter_index(key, self.parameter_labels)])

    def keys(self):
        return range(self.n_parameters)

    def values(self):
        return iter(self.parameters)

    def items(self):
        for index, value in enumerate(self.parameters):
            yield index, value

    def with_data(
        self,
        fitted_data: Mapping[float | int, BootstrapData],
    ) -> "FitScanResultWithData":
        return FitScanResultWithData(
            parameters=self.parameters,
            scipy_result=self.scipy_result,
            chi2=self.chi2,
            n_degrees_of_freedom=self.n_degrees_of_freedom,
            ansatz=self.ansatz,
            fit_range=self.fit_range,
            correlated=self.correlated,
            parameter_labels=self.parameter_labels,
            priors=self.priors,
            regularization=self.regularization,
            condition_number_threshold=self.condition_number_threshold,
            covariance=self.covariance,
            fitted_data=fitted_data,
        )


@dataclass(frozen=True)
class FitScanResultWithData(FitScanResult):
    """Fit-scan result retaining the fitted data points."""

    fitted_data: Mapping[float | int, BootstrapData] | None = None

    def without_data(self) -> FitScanResult:
        return FitScanResult(
            parameters=self.parameters,
            scipy_result=self.scipy_result,
            chi2=self.chi2,
            n_degrees_of_freedom=self.n_degrees_of_freedom,
            ansatz=self.ansatz,
            fit_range=self.fit_range,
            correlated=self.correlated,
            parameter_labels=self.parameter_labels,
            priors=self.priors,
            regularization=self.regularization,
            condition_number_threshold=self.condition_number_threshold,
            covariance=self.covariance,
        )


@dataclass(frozen=True)
class FitResult:
    """Full bootstrap fit result without storing fitted data points."""

    parameters: Mapping[int, BootstrapData]
    chi2: float
    n_degrees_of_freedom: int
    ansatz: Ansatz
    fit_range: FitRange
    correlated: bool
    parameter_labels: Mapping[int, object] | None = None
    priors: GaussianPriors | None = None
    regularization: MatrixRegularization | None = None
    condition_number_threshold: float = 1.0e13
    covariance: np.ndarray | None = None

    @property
    def reduced_chi2(self) -> float:
        return self.chi2 / self.n_degrees_of_freedom

    @property
    def n_parameters(self) -> int:
        return len(self.parameters)

    def __len__(self) -> int:
        return self.n_parameters

    def __iter__(self):
        return (self.parameters[index] for index in sorted(self.parameters))

    def __getitem__(self, key: int | object) -> BootstrapData:
        return self.parameters[_parameter_index(key, self.parameter_labels)]

    def keys(self):
        return self.parameters.keys()

    def values(self):
        return self.parameters.values()

    def items(self):
        return self.parameters.items()

    def with_data(
        self,
        fitted_data: Mapping[float | int, BootstrapData],
    ) -> "FitResultWithData":
        return FitResultWithData(
            parameters=self.parameters,
            chi2=self.chi2,
            n_degrees_of_freedom=self.n_degrees_of_freedom,
            ansatz=self.ansatz,
            fit_range=self.fit_range,
            correlated=self.correlated,
            parameter_labels=self.parameter_labels,
            priors=self.priors,
            regularization=self.regularization,
            condition_number_threshold=self.condition_number_threshold,
            covariance=self.covariance,
            fitted_data=fitted_data,
        )


@dataclass(frozen=True)
class FitResultWithData(FitResult):
    """Full bootstrap fit result retaining the fitted data points."""

    fitted_data: Mapping[float | int, BootstrapData] | None = None

    def without_data(self) -> FitResult:
        return FitResult(
            parameters=self.parameters,
            chi2=self.chi2,
            n_degrees_of_freedom=self.n_degrees_of_freedom,
            ansatz=self.ansatz,
            fit_range=self.fit_range,
            correlated=self.correlated,
            parameter_labels=self.parameter_labels,
            priors=self.priors,
            regularization=self.regularization,
            condition_number_threshold=self.condition_number_threshold,
            covariance=self.covariance,
        )


def fit_scan(
    data: Mapping[float | int, BootstrapData],
    ansatz: Ansatz,
    *,
    initial_guess: Sequence[float],
    correlated: bool = False,
    fit_range: FitRange | None = None,
    priors: GaussianPriors | Sequence[str] | Mapping[int, str] | None = None,
    parameter_labels: Mapping[int, object] | None = None,
    regularization: MatrixRegularization | None = None,
    condition_number_threshold: float = 1.0e13,
    covariance: np.ndarray | None = None,
    with_data: bool = False,
    optimizer_options: Mapping[str, Any] | None = None,
) -> FitScanResult:
    """Fit central values and return a scan result."""
    ordered_data, selected_indices = _select_data(data, fit_range)
    coordinates = np.asarray(list(ordered_data.keys()))
    center_values = np.asarray([value.mean for value in ordered_data.values()], dtype=float)
    inverse_variances = np.asarray(
        [1.0 / float(value.variance) for value in ordered_data.values()],
        dtype=float,
    )
    n_parameters = len(initial_guess)
    priors = _normalize_priors(priors)
    fit_range = _fit_range_from_coordinates(coordinates, fit_range)
    optimizer_options = _optimizer_options(optimizer_options)

    uncorrelated_residuals = UncorrelatedChi2Residuals(
        ansatz=ansatz,
        coordinates=coordinates,
        center_values=center_values,
        inverse_variances=inverse_variances,
        n_parameters=n_parameters,
        parameter_labels=parameter_labels,
        priors=priors,
        t1=fit_range.lower,
        t2=fit_range.upper,
    )
    residuals = uncorrelated_residuals
    current_initial_guess = np.asarray(initial_guess, dtype=float)

    if correlated:
        selected_covariance = _selected_covariance_matrix(
            data,
            ordered_data,
            selected_indices,
            covariance,
        )
        uncorrelated_result = scipy.optimize.least_squares(
            uncorrelated_residuals,
            current_initial_guess,
            **optimizer_options,
        )
        _validate_optimizer_success(uncorrelated_result)
        current_initial_guess = uncorrelated_result.x
        residuals = CorrelatedChi2Residuals(
            ansatz=ansatz,
            coordinates=coordinates,
            center_values=center_values,
            inverse_cholesky_covariance=inverse_cholesky_covariance_matrix(
                selected_covariance,
                regularization=regularization,
                condition_number_threshold=condition_number_threshold,
            ),
            n_parameters=n_parameters,
            parameter_labels=parameter_labels,
            priors=priors,
            t1=fit_range.lower,
            t2=fit_range.upper,
        )

    scipy_result = scipy.optimize.least_squares(
        residuals,
        current_initial_guess,
        **optimizer_options,
    )
    _validate_optimizer_success(scipy_result)
    chi2 = Chi2(residuals)(scipy_result.x)
    result = FitScanResult(
        parameters=scipy_result.x,
        scipy_result=scipy_result,
        chi2=chi2,
        n_degrees_of_freedom=residuals.n_degrees_of_freedom,
        ansatz=ansatz,
        fit_range=fit_range,
        correlated=correlated,
        parameter_labels=parameter_labels,
        priors=priors,
        regularization=regularization,
        condition_number_threshold=condition_number_threshold,
        covariance=selected_covariance if correlated else None,
    )
    if with_data:
        return result.with_data(ordered_data)
    return result


def full_fit(
    data: Mapping[float | int, BootstrapData],
    scan_result: FitScanResult,
    *,
    with_data: bool = False,
    optimizer_options: Mapping[str, Any] | None = None,
) -> FitResult:
    """Fit every bootstrap replica using a scan result as initial guess."""
    ordered_data, _ = _select_data(data, scan_result.fit_range)
    _validate_bootstrap_compatibility(ordered_data.values())
    optimizer_options = _optimizer_options(optimizer_options)

    mean_scan = fit_scan(
        ordered_data,
        scan_result.ansatz,
        initial_guess=scan_result.parameters,
        correlated=scan_result.correlated,
        fit_range=scan_result.fit_range,
        priors=scan_result.priors,
        parameter_labels=scan_result.parameter_labels,
        regularization=scan_result.regularization,
        condition_number_threshold=scan_result.condition_number_threshold,
        covariance=scan_result.covariance,
        with_data=False,
        optimizer_options=optimizer_options,
    )
    inverse_cholesky_covariance = None
    if mean_scan.correlated:
        inverse_cholesky_covariance = inverse_cholesky_covariance_matrix(
            mean_scan.covariance,
            regularization=mean_scan.regularization,
            condition_number_threshold=mean_scan.condition_number_threshold,
        )

    parameter_samples = np.zeros(
        (
            _n_bootstrap_samples(ordered_data.values()),
            mean_scan.n_parameters,
        ),
        dtype=float,
    )
    for sample_index in range(parameter_samples.shape[0]):
        replica_result = _fit_replica(
            ordered_data,
            mean_scan,
            sample_index,
            optimizer_options,
            inverse_cholesky_covariance,
        )
        parameter_samples[sample_index, :] = replica_result.x

    sample_set_ids = _union_sample_set_ids(ordered_data.values())
    bin_size = _combined_bin_sizes(ordered_data.values())
    parameters = {
        index: BootstrapData(
            mean_scan.parameters[index],
            parameter_samples[:, index],
            bin_size,
            sample_set_ids,
        )
        for index in range(mean_scan.n_parameters)
    }
    result = FitResult(
        parameters=parameters,
        chi2=mean_scan.chi2,
        n_degrees_of_freedom=mean_scan.n_degrees_of_freedom,
        ansatz=mean_scan.ansatz,
        fit_range=mean_scan.fit_range,
        correlated=mean_scan.correlated,
        parameter_labels=mean_scan.parameter_labels,
        priors=mean_scan.priors,
        regularization=mean_scan.regularization,
        condition_number_threshold=mean_scan.condition_number_threshold,
        covariance=mean_scan.covariance,
    )
    if with_data:
        return result.with_data(ordered_data)
    return result


def _fit_replica(
    data: Mapping[float | int, BootstrapData],
    scan_result: FitScanResult,
    sample_index: int,
    optimizer_options: Mapping[str, Any],
    inverse_cholesky_covariance: np.ndarray | None,
) -> scipy.optimize.OptimizeResult:
    coordinates = np.asarray(list(data.keys()))
    center_values = np.asarray(
        [value.bootstrap_samples[sample_index] for value in data.values()],
        dtype=float,
    )
    inverse_variances = np.asarray(
        [1.0 / float(value.variance) for value in data.values()],
        dtype=float,
    )
    if scan_result.correlated:
        if inverse_cholesky_covariance is None:
            raise ValueError("inverse_cholesky_covariance is required.")
        residuals = CorrelatedChi2Residuals(
            ansatz=scan_result.ansatz,
            coordinates=coordinates,
            center_values=center_values,
            inverse_cholesky_covariance=inverse_cholesky_covariance,
            n_parameters=scan_result.n_parameters,
            parameter_labels=scan_result.parameter_labels,
            priors=scan_result.priors,
            t1=scan_result.fit_range.lower,
            t2=scan_result.fit_range.upper,
        )
    else:
        residuals = UncorrelatedChi2Residuals(
            ansatz=scan_result.ansatz,
            coordinates=coordinates,
            center_values=center_values,
            inverse_variances=inverse_variances,
            n_parameters=scan_result.n_parameters,
            parameter_labels=scan_result.parameter_labels,
            priors=scan_result.priors,
            t1=scan_result.fit_range.lower,
            t2=scan_result.fit_range.upper,
        )
    result = scipy.optimize.least_squares(
        residuals,
        scan_result.parameters,
        **optimizer_options,
    )
    _validate_optimizer_success(result)
    return result


def _select_data(
    data: Mapping[float | int, BootstrapData],
    fit_range: FitRange | None,
) -> tuple[dict[float | int, BootstrapData], np.ndarray]:
    if not data:
        raise ValueError("data must not be empty.")
    ordered_keys = sorted(data)
    selected_positions = [
        index
        for index, key in enumerate(ordered_keys)
        if fit_range is None or fit_range.contains(key)
    ]
    selected = {
        ordered_keys[index]: data[ordered_keys[index]]
        for index in selected_positions
    }
    if not selected:
        raise ValueError("fit range selects no data points.")
    if any(value.shape != () for value in selected.values()):
        raise ValueError("fit functions require scalar BootstrapData values.")
    return selected, np.asarray(selected_positions, dtype=int)


def _selected_covariance_matrix(
    data: Mapping[float | int, BootstrapData],
    selected_data: Mapping[float | int, BootstrapData],
    selected_indices: np.ndarray,
    covariance: np.ndarray | None,
) -> np.ndarray:
    if covariance is None:
        return covariance_matrix(list(selected_data.values()))
    covariance = np.asarray(covariance, dtype=float)
    n_data_points = len(data)
    if covariance.shape == (len(selected_data), len(selected_data)):
        return covariance
    if covariance.shape != (n_data_points, n_data_points):
        raise ValueError(
            "covariance must match either all data points or selected data points."
        )
    return covariance[np.ix_(selected_indices, selected_indices)]


def _fit_range_from_coordinates(
    coordinates: np.ndarray,
    fit_range: FitRange | None,
) -> FitRange:
    if fit_range is not None:
        return fit_range
    return FitRange(
        lower=coordinates[0].item() if hasattr(coordinates[0], "item") else coordinates[0],
        upper=coordinates[-1].item()
        if hasattr(coordinates[-1], "item")
        else coordinates[-1],
    )


def _normalize_priors(
    priors: GaussianPriors | Sequence[str] | Mapping[int, str] | None,
) -> GaussianPriors | None:
    if priors is None or isinstance(priors, GaussianPriors):
        return priors
    return GaussianPriors.from_strings(priors)


def _optimizer_options(options: Mapping[str, Any] | None) -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "method": "lm",
        "ftol": 1.0e-12,
        "gtol": 1.0e-12,
        "xtol": 1.0e-12,
    }
    if options is not None:
        defaults.update(options)
    return defaults


def _validate_optimizer_success(result: scipy.optimize.OptimizeResult) -> None:
    if not result.success:
        raise RuntimeError(f"least_squares failed: {result.message}")


def _validate_bootstrap_compatibility(values) -> None:
    values = list(values)
    n_bootstrap_samples = values[0].n_bootstrap_samples
    for value in values[1:]:
        if value.n_bootstrap_samples != n_bootstrap_samples:
            raise ValueError("all data points must have the same bootstrap count.")


def _n_bootstrap_samples(values) -> int:
    values = list(values)
    return values[0].n_bootstrap_samples


def _combined_bin_sizes(values):
    values = list(values)
    bin_sizes = {}
    for value in values:
        if isinstance(value.bin_size, Mapping):
            for sample_set_id in value.sample_set_ids:
                bin_sizes[sample_set_id] = value.bin_size[sample_set_id]
        else:
            for sample_set_id in value.sample_set_ids:
                bin_sizes[sample_set_id] = value.bin_size
    if len(set(bin_sizes.values())) == 1:
        return next(iter(bin_sizes.values()))
    return bin_sizes


def _union_sample_set_ids(values) -> tuple[str, ...]:
    sample_set_ids: list[str] = []
    for value in values:
        for sample_set_id in value.sample_set_ids:
            if sample_set_id not in sample_set_ids:
                sample_set_ids.append(sample_set_id)
    return tuple(sample_set_ids)


def _parameter_index(key: int | object, labels: Mapping[int, object] | None) -> int:
    if isinstance(key, int):
        return key
    if labels is None:
        raise KeyError(key)
    for index, label in labels.items():
        if label == key:
            return index
    raise KeyError(key)
