"""Least-squares fitting helpers and fit-result containers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import scipy.optimize

from bootstrap_analysis.bootstrap import BootstrapData
from bootstrap_analysis.covariance import DataCovariance
from bootstrap_analysis.covariance import MatrixRegularization
from bootstrap_analysis.covariance import covariance_matrix
from bootstrap_analysis.covariance import inverse_cholesky_covariance_matrix
from bootstrap_analysis.priors import GaussianPriors
from bootstrap_analysis.residuals import (
    Ansatz,
    Chi2,
    CombinedCorrelatedChi2Residuals,
    CombinedDataSetChi2,
    CombinedUncorrelatedChi2Residuals,
    CorrelatedChi2Residuals,
    UncorrelatedChi2Residuals,
)


DataSetKey = object
DataPointKey = float | int
BootstrapDataMap = Mapping[DataPointKey, BootstrapData]
CombinedBootstrapDataMap = Mapping[DataSetKey, BootstrapDataMap]
AnsatzMap = Mapping[DataSetKey, Ansatz]


@dataclass(frozen=True)
class FitRange:
    lower: float | int
    upper: float | int

    def contains(self, value: float | int) -> bool:
        return self.lower <= value <= self.upper


FitRangeMap = Mapping[DataSetKey, FitRange]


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
    chi2_function: Chi2 | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "parameters", np.asarray(self.parameters, dtype=float))

    @property
    def reduced_chi2(self) -> float:
        return self.chi2 / self.n_degrees_of_freedom

    @property
    def n_parameters(self) -> int:
        return self.parameters.shape[0]

    def __repr__(self) -> str:
        return (
            "FitScanResult("
            f"parameters={self.parameters}, "
            f"chi2/dof={self.reduced_chi2:.8g}, "
            f"chi2={self.chi2:.8g}, "
            f"dof={self.n_degrees_of_freedom}"
            ")"
        )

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
            chi2_function=self.chi2_function,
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
            chi2_function=self.chi2_function,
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
    chi2_function: Chi2 | None = None

    @property
    def reduced_chi2(self) -> float:
        return self.chi2 / self.n_degrees_of_freedom

    @property
    def n_parameters(self) -> int:
        return len(self.parameters)

    def __repr__(self) -> str:
        return (
            "FitResult("
            f"parameters={self.parameters}, "
            f"chi2/dof={self.reduced_chi2:.8g}, "
            f"chi2={self.chi2:.8g}, "
            f"dof={self.n_degrees_of_freedom}"
            ")"
        )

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
            chi2_function=self.chi2_function,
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
            chi2_function=self.chi2_function,
        )


@dataclass(frozen=True)
class CombinedFitScanResult:
    """Combined fit result for central values without storing fitted data."""

    parameters: np.ndarray
    scipy_result: scipy.optimize.OptimizeResult
    chi2: float
    n_degrees_of_freedom: int
    ansaetze: AnsatzMap
    fit_ranges: FitRangeMap
    correlated: bool
    parameter_labels: Mapping[int, object] | None = None
    priors: GaussianPriors | None = None
    regularization: MatrixRegularization | None = None
    condition_number_threshold: float = 1.0e13
    covariance: np.ndarray | None = None
    chi2_function: CombinedDataSetChi2 | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "parameters", np.asarray(self.parameters, dtype=float))

    @property
    def reduced_chi2(self) -> float:
        return self.chi2 / self.n_degrees_of_freedom

    @property
    def n_parameters(self) -> int:
        return self.parameters.shape[0]

    def __repr__(self) -> str:
        return (
            "CombinedFitScanResult("
            f"parameters={self.parameters}, "
            f"chi2/dof={self.reduced_chi2:.8g}, "
            f"chi2={self.chi2:.8g}, "
            f"dof={self.n_degrees_of_freedom}"
            ")"
        )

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
        fitted_data: CombinedBootstrapDataMap,
    ) -> "CombinedFitScanResultWithData":
        return CombinedFitScanResultWithData(
            parameters=self.parameters,
            scipy_result=self.scipy_result,
            chi2=self.chi2,
            n_degrees_of_freedom=self.n_degrees_of_freedom,
            ansaetze=self.ansaetze,
            fit_ranges=self.fit_ranges,
            correlated=self.correlated,
            parameter_labels=self.parameter_labels,
            priors=self.priors,
            regularization=self.regularization,
            condition_number_threshold=self.condition_number_threshold,
            covariance=self.covariance,
            chi2_function=self.chi2_function,
            fitted_data=fitted_data,
        )


@dataclass(frozen=True)
class CombinedFitScanResultWithData(CombinedFitScanResult):
    """Combined scan result retaining the fitted data."""

    fitted_data: CombinedBootstrapDataMap | None = None

    def without_data(self) -> CombinedFitScanResult:
        return CombinedFitScanResult(
            parameters=self.parameters,
            scipy_result=self.scipy_result,
            chi2=self.chi2,
            n_degrees_of_freedom=self.n_degrees_of_freedom,
            ansaetze=self.ansaetze,
            fit_ranges=self.fit_ranges,
            correlated=self.correlated,
            parameter_labels=self.parameter_labels,
            priors=self.priors,
            regularization=self.regularization,
            condition_number_threshold=self.condition_number_threshold,
            covariance=self.covariance,
            chi2_function=self.chi2_function,
        )


@dataclass(frozen=True)
class CombinedFitResult:
    """Full combined bootstrap fit result without storing fitted data."""

    parameters: Mapping[int, BootstrapData]
    chi2: float
    n_degrees_of_freedom: int
    ansaetze: AnsatzMap
    fit_ranges: FitRangeMap
    correlated: bool
    parameter_labels: Mapping[int, object] | None = None
    priors: GaussianPriors | None = None
    regularization: MatrixRegularization | None = None
    condition_number_threshold: float = 1.0e13
    covariance: np.ndarray | None = None
    chi2_function: CombinedDataSetChi2 | None = None

    @property
    def reduced_chi2(self) -> float:
        return self.chi2 / self.n_degrees_of_freedom

    @property
    def n_parameters(self) -> int:
        return len(self.parameters)

    def __repr__(self) -> str:
        return (
            "CombinedFitResult("
            f"parameters={self.parameters}, "
            f"chi2/dof={self.reduced_chi2:.8g}, "
            f"chi2={self.chi2:.8g}, "
            f"dof={self.n_degrees_of_freedom}"
            ")"
        )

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
        fitted_data: CombinedBootstrapDataMap,
    ) -> "CombinedFitResultWithData":
        return CombinedFitResultWithData(
            parameters=self.parameters,
            chi2=self.chi2,
            n_degrees_of_freedom=self.n_degrees_of_freedom,
            ansaetze=self.ansaetze,
            fit_ranges=self.fit_ranges,
            correlated=self.correlated,
            parameter_labels=self.parameter_labels,
            priors=self.priors,
            regularization=self.regularization,
            condition_number_threshold=self.condition_number_threshold,
            covariance=self.covariance,
            chi2_function=self.chi2_function,
            fitted_data=fitted_data,
        )


@dataclass(frozen=True)
class CombinedFitResultWithData(CombinedFitResult):
    """Full combined bootstrap fit result retaining fitted data."""

    fitted_data: CombinedBootstrapDataMap | None = None

    def without_data(self) -> CombinedFitResult:
        return CombinedFitResult(
            parameters=self.parameters,
            chi2=self.chi2,
            n_degrees_of_freedom=self.n_degrees_of_freedom,
            ansaetze=self.ansaetze,
            fit_ranges=self.fit_ranges,
            correlated=self.correlated,
            parameter_labels=self.parameter_labels,
            priors=self.priors,
            regularization=self.regularization,
            condition_number_threshold=self.condition_number_threshold,
            covariance=self.covariance,
            chi2_function=self.chi2_function,
        )


def fit_scan(
    data: Mapping[float | int, BootstrapData],
    ansatz: Ansatz,
    *,
    initial_guess: Sequence[float] | scipy.optimize.OptimizeResult | None = None,
    n_parameters: int | None = None,
    correlated: bool = False,
    fit_range: FitRange | None = None,
    priors: GaussianPriors | Sequence[str] | Mapping[int, str] | None = None,
    parameter_labels: Mapping[int, object] | None = None,
    regularization: MatrixRegularization | None = None,
    condition_number_threshold: float = 1.0e13,
    covariance: np.ndarray | DataCovariance | None = None,
    with_data: bool = False,
    use_prior_means_as_initial_guess: bool = True,
    max_inferred_parameters: int = 200,
    optimizer_options: Mapping[str, Any] | None = None,
) -> FitScanResult:
    """Fit central values and return a scan result."""
    ordered_data, selected_indices = _select_data(data, fit_range)
    coordinates = np.asarray(list(ordered_data.keys()))
    center_values = np.asarray(
        [value.mean for value in ordered_data.values()],
        dtype=float,
    )
    inverse_variances = np.asarray(
        [1.0 / float(value.variance) for value in ordered_data.values()],
        dtype=float,
    )
    priors = _normalize_priors(priors)
    initial_guess, n_parameters = _initial_guess_and_parameter_count(
        ansatz,
        coordinates,
        center_values,
        initial_guess,
        n_parameters,
        priors,
        use_prior_means_as_initial_guess,
        max_inferred_parameters,
    )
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
    current_initial_guess = initial_guess
    selected_covariance = None

    if correlated:
        if isinstance(covariance, DataCovariance):
            inverse_cholesky_covariance = (
                _selected_inverse_cholesky_covariance_matrix(
                    data,
                    ordered_data,
                    selected_indices,
                    covariance,
                    regularization,
                    condition_number_threshold,
                )
            )
            selected_covariance = _selected_covariance_matrix(
                data,
                ordered_data,
                selected_indices,
                covariance,
            )
        else:
            selected_covariance = _selected_covariance_matrix(
                data,
                ordered_data,
                selected_indices,
                covariance,
            )
            inverse_cholesky_covariance = inverse_cholesky_covariance_matrix(
                selected_covariance,
                regularization=regularization,
                condition_number_threshold=condition_number_threshold,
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
            inverse_cholesky_covariance=inverse_cholesky_covariance,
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
    chi2_function = Chi2(residuals)
    chi2 = chi2_function(scipy_result.x)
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
        chi2_function=chi2_function,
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
        use_prior_means_as_initial_guess=False,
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
        chi2_function=mean_scan.chi2_function,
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
    center_values = np.asarray(
        [value.bootstrap_samples[sample_index] for value in data.values()],
        dtype=float,
    )
    residuals = _residuals_with_center_values(
        scan_result,
        center_values,
        inverse_cholesky_covariance,
    )
    result = scipy.optimize.least_squares(
        residuals,
        scan_result.parameters,
        **optimizer_options,
    )
    _validate_optimizer_success(result)
    return result


def direct_fit(
    data: Mapping[float | int, BootstrapData],
    ansatz: Ansatz,
    *,
    initial_guess: Sequence[float] | scipy.optimize.OptimizeResult | None = None,
    n_parameters: int | None = None,
    correlated: bool = False,
    fit_range: FitRange | None = None,
    priors: GaussianPriors | Sequence[str] | Mapping[int, str] | None = None,
    parameter_labels: Mapping[int, object] | None = None,
    regularization: MatrixRegularization | None = None,
    condition_number_threshold: float = 1.0e13,
    covariance: np.ndarray | DataCovariance | None = None,
    with_data: bool = False,
    use_prior_means_as_initial_guess: bool = True,
    max_inferred_parameters: int = 50,
    optimizer_options: Mapping[str, Any] | None = None,
) -> FitResult:
    """Run a fit scan followed by the full bootstrap fit."""
    scan_result = fit_scan(
        data,
        ansatz,
        initial_guess=initial_guess,
        n_parameters=n_parameters,
        correlated=correlated,
        fit_range=fit_range,
        priors=priors,
        parameter_labels=parameter_labels,
        regularization=regularization,
        condition_number_threshold=condition_number_threshold,
        covariance=covariance,
        with_data=False,
        use_prior_means_as_initial_guess=use_prior_means_as_initial_guess,
        max_inferred_parameters=max_inferred_parameters,
        optimizer_options=optimizer_options,
    )
    return full_fit(
        data,
        scan_result,
        with_data=with_data,
        optimizer_options=optimizer_options,
    )


def combined_fit_scan(
    data: CombinedBootstrapDataMap,
    ansaetze: AnsatzMap,
    *,
    initial_guess: Sequence[float] | scipy.optimize.OptimizeResult | None = None,
    n_parameters: int | None = None,
    correlated: bool = False,
    fit_ranges: FitRangeMap | None = None,
    priors: GaussianPriors | Sequence[str] | Mapping[int, str] | None = None,
    parameter_labels: Mapping[int, object] | None = None,
    regularization: MatrixRegularization | None = None,
    condition_number_threshold: float = 1.0e13,
    covariance: np.ndarray | DataCovariance | None = None,
    with_data: bool = False,
    use_prior_means_as_initial_guess: bool = True,
    max_inferred_parameters: int = 200,
    optimizer_options: Mapping[str, Any] | None = None,
) -> CombinedFitScanResult:
    """Fit central values for a combined fit over multiple data sets."""
    _validate_combined_keys(data, ansaetze)
    selected_data, selected_indices = _select_combined_data(data, fit_ranges)
    ordered_ansaetze = {key: ansaetze[key] for key in selected_data}
    coordinates = _combined_coordinates(selected_data)
    center_values = _combined_center_values(selected_data, sample_index=None)
    inverse_variances = _combined_inverse_variances(selected_data)
    flat_center_values = _flatten_mapping_values(center_values)
    priors = _normalize_priors(priors)
    initial_guess, n_parameters = _combined_initial_guess_and_parameter_count(
        ordered_ansaetze,
        coordinates,
        flat_center_values,
        initial_guess,
        n_parameters,
        priors,
        use_prior_means_as_initial_guess,
        max_inferred_parameters,
    )
    fit_ranges = _combined_fit_ranges(selected_data, fit_ranges)
    optimizer_options = _optimizer_options(optimizer_options)

    uncorrelated_residuals = CombinedUncorrelatedChi2Residuals(
        ansaetze=ordered_ansaetze,
        coordinates=coordinates,
        center_values=center_values,
        inverse_variances=inverse_variances,
        n_parameters=n_parameters,
        parameter_labels=parameter_labels,
        priors=priors,
        fit_ranges=_fit_range_tuples(fit_ranges),
    )
    residuals = uncorrelated_residuals
    current_initial_guess = initial_guess
    selected_covariance = None

    if correlated:
        if isinstance(covariance, DataCovariance):
            inverse_cholesky_covariance = (
                _selected_combined_inverse_cholesky_covariance_matrix(
                    data,
                    selected_data,
                    selected_indices,
                    covariance,
                    regularization,
                    condition_number_threshold,
                )
            )
            selected_covariance = _selected_combined_covariance_matrix(
                data,
                selected_data,
                selected_indices,
                covariance,
            )
        else:
            selected_covariance = _selected_combined_covariance_matrix(
                data,
                selected_data,
                selected_indices,
                covariance,
            )
            inverse_cholesky_covariance = inverse_cholesky_covariance_matrix(
                selected_covariance,
                regularization=regularization,
                condition_number_threshold=condition_number_threshold,
            )
        uncorrelated_result = scipy.optimize.least_squares(
            uncorrelated_residuals,
            current_initial_guess,
            **optimizer_options,
        )
        _validate_optimizer_success(uncorrelated_result)
        current_initial_guess = uncorrelated_result.x
        residuals = CombinedCorrelatedChi2Residuals(
            ansaetze=ordered_ansaetze,
            coordinates=coordinates,
            center_values=center_values,
            inverse_cholesky_covariance=inverse_cholesky_covariance,
            n_parameters=n_parameters,
            parameter_labels=parameter_labels,
            priors=priors,
            fit_ranges=_fit_range_tuples(fit_ranges),
        )

    scipy_result = scipy.optimize.least_squares(
        residuals,
        current_initial_guess,
        **optimizer_options,
    )
    _validate_optimizer_success(scipy_result)
    chi2_function = CombinedDataSetChi2(residuals)
    chi2 = chi2_function(scipy_result.x)
    result = CombinedFitScanResult(
        parameters=scipy_result.x,
        scipy_result=scipy_result,
        chi2=chi2,
        n_degrees_of_freedom=residuals.n_degrees_of_freedom,
        ansaetze=ordered_ansaetze,
        fit_ranges=fit_ranges,
        correlated=correlated,
        parameter_labels=parameter_labels,
        priors=priors,
        regularization=regularization,
        condition_number_threshold=condition_number_threshold,
        covariance=selected_covariance,
        chi2_function=chi2_function,
    )
    if with_data:
        return result.with_data(selected_data)
    return result


def full_combined_fit(
    data: CombinedBootstrapDataMap,
    scan_result: CombinedFitScanResult,
    *,
    with_data: bool = False,
    optimizer_options: Mapping[str, Any] | None = None,
) -> CombinedFitResult:
    """Fit every bootstrap replica for a combined fit."""
    selected_data, _ = _select_combined_data(data, scan_result.fit_ranges)
    flat_data = _flatten_combined_data(selected_data)
    _validate_bootstrap_compatibility(flat_data)
    optimizer_options = _optimizer_options(optimizer_options)

    mean_scan = combined_fit_scan(
        selected_data,
        scan_result.ansaetze,
        initial_guess=scan_result.parameters,
        correlated=scan_result.correlated,
        fit_ranges=scan_result.fit_ranges,
        priors=scan_result.priors,
        parameter_labels=scan_result.parameter_labels,
        regularization=scan_result.regularization,
        condition_number_threshold=scan_result.condition_number_threshold,
        covariance=scan_result.covariance,
        with_data=False,
        use_prior_means_as_initial_guess=False,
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
            _n_bootstrap_samples(flat_data),
            mean_scan.n_parameters,
        ),
        dtype=float,
    )
    for sample_index in range(parameter_samples.shape[0]):
        replica_result = _fit_combined_replica(
            selected_data,
            mean_scan,
            sample_index,
            optimizer_options,
            inverse_cholesky_covariance,
        )
        parameter_samples[sample_index, :] = replica_result.x

    parameters = {
        index: BootstrapData(
            mean_scan.parameters[index],
            parameter_samples[:, index],
            _combined_bin_sizes(flat_data),
            _union_sample_set_ids(flat_data),
        )
        for index in range(mean_scan.n_parameters)
    }
    result = CombinedFitResult(
        parameters=parameters,
        chi2=mean_scan.chi2,
        n_degrees_of_freedom=mean_scan.n_degrees_of_freedom,
        ansaetze=mean_scan.ansaetze,
        fit_ranges=mean_scan.fit_ranges,
        correlated=mean_scan.correlated,
        parameter_labels=mean_scan.parameter_labels,
        priors=mean_scan.priors,
        regularization=mean_scan.regularization,
        condition_number_threshold=mean_scan.condition_number_threshold,
        covariance=mean_scan.covariance,
        chi2_function=mean_scan.chi2_function,
    )
    if with_data:
        return result.with_data(selected_data)
    return result


def direct_combined_fit(
    data: CombinedBootstrapDataMap,
    ansaetze: AnsatzMap,
    *,
    initial_guess: Sequence[float] | scipy.optimize.OptimizeResult | None = None,
    n_parameters: int | None = None,
    correlated: bool = False,
    fit_ranges: FitRangeMap | None = None,
    priors: GaussianPriors | Sequence[str] | Mapping[int, str] | None = None,
    parameter_labels: Mapping[int, object] | None = None,
    regularization: MatrixRegularization | None = None,
    condition_number_threshold: float = 1.0e13,
    covariance: np.ndarray | DataCovariance | None = None,
    with_data: bool = False,
    use_prior_means_as_initial_guess: bool = True,
    max_inferred_parameters: int = 200,
    optimizer_options: Mapping[str, Any] | None = None,
) -> CombinedFitResult:
    """Run combined scan and full bootstrap fit in one call."""
    scan_result = combined_fit_scan(
        data,
        ansaetze,
        initial_guess=initial_guess,
        n_parameters=n_parameters,
        correlated=correlated,
        fit_ranges=fit_ranges,
        priors=priors,
        parameter_labels=parameter_labels,
        regularization=regularization,
        condition_number_threshold=condition_number_threshold,
        covariance=covariance,
        with_data=False,
        use_prior_means_as_initial_guess=use_prior_means_as_initial_guess,
        max_inferred_parameters=max_inferred_parameters,
        optimizer_options=optimizer_options,
    )
    return full_combined_fit(
        data,
        scan_result,
        with_data=with_data,
        optimizer_options=optimizer_options,
    )


def _initial_guess_and_parameter_count(
    ansatz: Ansatz,
    coordinates: np.ndarray,
    center_values: np.ndarray,
    initial_guess: Sequence[float] | scipy.optimize.OptimizeResult | None,
    n_parameters: int | None,
    priors: GaussianPriors | None,
    use_prior_means_as_initial_guess: bool,
    max_inferred_parameters: int,
) -> tuple[np.ndarray, int]:
    from_optimizer_result = isinstance(initial_guess, scipy.optimize.OptimizeResult)
    if from_optimizer_result:
        initial_guess = initial_guess.x
    if initial_guess is None:
        if n_parameters is None:
            n_parameters = _infer_n_parameters(
                ansatz,
                coordinates,
                center_values,
                max_inferred_parameters,
            )
        initial_guess = np.full(n_parameters, 0.1, dtype=float)
    else:
        initial_guess = np.asarray(initial_guess, dtype=float)
        if initial_guess.ndim != 1:
            raise ValueError("initial_guess must be one-dimensional.")
        if n_parameters is None:
            n_parameters = initial_guess.shape[0]
        elif initial_guess.shape[0] != n_parameters:
            raise ValueError("initial_guess length must match n_parameters.")

    _validate_n_parameters(n_parameters)
    if use_prior_means_as_initial_guess and not from_optimizer_result:
        initial_guess = _apply_prior_means_to_initial_guess(initial_guess, priors)
    return initial_guess, n_parameters


def _infer_n_parameters(
    ansatz: Ansatz,
    coordinates: np.ndarray,
    center_values: np.ndarray,
    max_inferred_parameters: int,
) -> int:
    if max_inferred_parameters < 1:
        raise ValueError("max_inferred_parameters must be positive.")
    for n_parameters in range(1, max_inferred_parameters + 1):
        try:
            values = np.asarray(ansatz([0.1] * n_parameters, coordinates), dtype=float)
        except IndexError:
            continue
        if values.reshape(-1).shape == center_values.reshape(-1).shape:
            return n_parameters
    raise ValueError(
        "Could not infer the number of fit parameters. Specify n_parameters "
        "or initial_guess explicitly."
    )


def _validate_n_parameters(n_parameters: int) -> None:
    if not isinstance(n_parameters, int):
        raise TypeError("n_parameters must be an integer.")
    if n_parameters < 1:
        raise ValueError("n_parameters must be positive.")


def _apply_prior_means_to_initial_guess(
    initial_guess: np.ndarray,
    priors: GaussianPriors | None,
) -> np.ndarray:
    if priors is None:
        return initial_guess
    updated_guess = initial_guess.copy()
    for parameter_index, mean in zip(
        priors.parameter_indices,
        priors.means,
        strict=True,
    ):
        if parameter_index >= updated_guess.shape[0]:
            raise ValueError("prior index exceeds the number of fit parameters.")
        updated_guess[parameter_index] = mean
    return updated_guess


def _residuals_with_center_values(
    scan_result: FitScanResult,
    center_values: np.ndarray,
    inverse_cholesky_covariance: np.ndarray | None,
):
    if scan_result.chi2_function is None:
        raise ValueError("scan_result must contain a chi2_function.")
    residuals = scan_result.chi2_function.residuals
    if isinstance(residuals, CorrelatedChi2Residuals):
        if inverse_cholesky_covariance is None:
            raise ValueError("inverse_cholesky_covariance is required.")
        return CorrelatedChi2Residuals(
            ansatz=residuals.ansatz,
            coordinates=residuals.coordinates,
            center_values=center_values,
            inverse_cholesky_covariance=inverse_cholesky_covariance,
            n_parameters=residuals.n_parameters,
            parameter_labels=residuals.parameter_labels,
            priors=residuals.priors,
            t1=residuals.t1,
            t2=residuals.t2,
        )
    return UncorrelatedChi2Residuals(
        ansatz=residuals.ansatz,
        coordinates=residuals.coordinates,
        center_values=center_values,
        inverse_variances=residuals.inverse_variances,
        n_parameters=residuals.n_parameters,
        parameter_labels=residuals.parameter_labels,
        priors=residuals.priors,
        t1=residuals.t1,
        t2=residuals.t2,
    )


def _fit_combined_replica(
    data: CombinedBootstrapDataMap,
    scan_result: CombinedFitScanResult,
    sample_index: int,
    optimizer_options: Mapping[str, Any],
    inverse_cholesky_covariance: np.ndarray | None,
) -> scipy.optimize.OptimizeResult:
    center_values = _combined_center_values(data, sample_index=sample_index)
    residuals = _combined_residuals_with_center_values(
        scan_result,
        center_values,
        inverse_cholesky_covariance,
    )
    result = scipy.optimize.least_squares(
        residuals,
        scan_result.parameters,
        **optimizer_options,
    )
    _validate_optimizer_success(result)
    return result


def _combined_residuals_with_center_values(
    scan_result: CombinedFitScanResult,
    center_values: Mapping[DataSetKey, np.ndarray],
    inverse_cholesky_covariance: np.ndarray | None,
):
    if scan_result.chi2_function is None:
        raise ValueError("scan_result must contain a chi2_function.")
    residuals = scan_result.chi2_function.residuals
    if isinstance(residuals, CombinedCorrelatedChi2Residuals):
        if inverse_cholesky_covariance is None:
            raise ValueError("inverse_cholesky_covariance is required.")
        return CombinedCorrelatedChi2Residuals(
            ansaetze=residuals.ansaetze,
            coordinates=residuals.coordinates,
            center_values=center_values,
            inverse_cholesky_covariance=inverse_cholesky_covariance,
            n_parameters=residuals.n_parameters,
            parameter_labels=residuals.parameter_labels,
            priors=residuals.priors,
            fit_ranges=residuals.fit_ranges,
        )
    return CombinedUncorrelatedChi2Residuals(
        ansaetze=residuals.ansaetze,
        coordinates=residuals.coordinates,
        center_values=center_values,
        inverse_variances=residuals.inverse_variances,
        n_parameters=residuals.n_parameters,
        parameter_labels=residuals.parameter_labels,
        priors=residuals.priors,
        fit_ranges=residuals.fit_ranges,
    )


def _combined_initial_guess_and_parameter_count(
    ansaetze: AnsatzMap,
    coordinates: Mapping[DataSetKey, np.ndarray],
    flat_center_values: np.ndarray,
    initial_guess: Sequence[float] | scipy.optimize.OptimizeResult | None,
    n_parameters: int | None,
    priors: GaussianPriors | None,
    use_prior_means_as_initial_guess: bool,
    max_inferred_parameters: int,
) -> tuple[np.ndarray, int]:
    combined_ansatz = _combined_ansatz(ansaetze)
    return _initial_guess_and_parameter_count(
        combined_ansatz,
        coordinates,
        flat_center_values,
        initial_guess,
        n_parameters,
        priors,
        use_prior_means_as_initial_guess,
        max_inferred_parameters,
    )


def _combined_ansatz(ansaetze: AnsatzMap):
    def ansatz(parameters, coordinates):
        values = [
            np.asarray(ansaetze[key](parameters, coordinates[key]), dtype=float)
            .reshape(-1)
            for key in ansaetze
        ]
        return np.concatenate(values)

    return ansatz


def _validate_combined_keys(
    data: CombinedBootstrapDataMap,
    ansaetze: AnsatzMap,
) -> None:
    if not data:
        raise ValueError("data must not be empty.")
    if set(data) != set(ansaetze):
        raise ValueError("data and ansaetze must have matching outer keys.")


def _select_combined_data(
    data: CombinedBootstrapDataMap,
    fit_ranges: FitRangeMap | None,
) -> tuple[dict[DataSetKey, dict[DataPointKey, BootstrapData]], np.ndarray]:
    _validate_optional_mapping_keys(data, fit_ranges, "fit_ranges")
    selected_data = {}
    selected_positions = []
    flat_position = 0
    for data_set_key, data_points in data.items():
        fit_range = None if fit_ranges is None else fit_ranges.get(data_set_key)
        selected_points = {}
        for coordinate in sorted(data_points):
            if fit_range is None or fit_range.contains(coordinate):
                selected_points[coordinate] = data_points[coordinate]
                selected_positions.append(flat_position)
            flat_position += 1
        if not selected_points:
            raise ValueError(f"fit range selects no points for {data_set_key!r}.")
        if any(value.shape != () for value in selected_points.values()):
            raise ValueError("fit functions require scalar BootstrapData values.")
        selected_data[data_set_key] = selected_points
    return selected_data, np.asarray(selected_positions, dtype=int)


def _combined_coordinates(
    data: CombinedBootstrapDataMap,
) -> dict[DataSetKey, np.ndarray]:
    return {
        data_set_key: np.asarray(list(data_points.keys()))
        for data_set_key, data_points in data.items()
    }


def _combined_center_values(
    data: CombinedBootstrapDataMap,
    sample_index: int | None,
) -> dict[DataSetKey, np.ndarray]:
    if sample_index is None:
        return {
            key: np.asarray([value.mean for value in data_points.values()])
            for key, data_points in data.items()
        }
    return {
        key: np.asarray(
            [value.bootstrap_samples[sample_index] for value in data_points.values()]
        )
        for key, data_points in data.items()
    }


def _combined_inverse_variances(
    data: CombinedBootstrapDataMap,
) -> dict[DataSetKey, np.ndarray]:
    return {
        key: np.asarray([1.0 / float(value.variance) for value in data_points.values()])
        for key, data_points in data.items()
    }


def _combined_fit_ranges(
    data: CombinedBootstrapDataMap,
    fit_ranges: FitRangeMap | None,
) -> dict[DataSetKey, FitRange]:
    if fit_ranges is not None:
        return {
            key: fit_ranges[key]
            if key in fit_ranges
            else _fit_range_from_coordinates(np.asarray(list(data_points.keys())), None)
            for key, data_points in data.items()
        }
    return {
        key: _fit_range_from_coordinates(np.asarray(list(data_points.keys())), None)
        for key, data_points in data.items()
    }


def _fit_range_tuples(
    fit_ranges: FitRangeMap,
) -> dict[DataSetKey, tuple[float | int, float | int]]:
    return {
        key: (fit_range.lower, fit_range.upper)
        for key, fit_range in fit_ranges.items()
    }


def _selected_combined_covariance_matrix(
    data: CombinedBootstrapDataMap,
    selected_data: CombinedBootstrapDataMap,
    selected_indices: np.ndarray,
    covariance: np.ndarray | DataCovariance | None,
) -> np.ndarray:
    if covariance is None:
        return covariance_matrix(_flatten_combined_data(selected_data))
    if isinstance(covariance, DataCovariance):
        n_selected_points = len(_flatten_combined_data(selected_data))
        if covariance.n_data_points == n_selected_points:
            return covariance.covariance_matrix()
        n_data_points = len(_flatten_combined_data(data))
        if covariance.n_data_points != n_data_points:
            raise ValueError(
                "covariance must match either all data points or selected data points."
            )
        return covariance.covariance_matrix(selected_indices)
    covariance = np.asarray(covariance, dtype=float)
    n_selected_points = len(_flatten_combined_data(selected_data))
    if covariance.shape == (n_selected_points, n_selected_points):
        return covariance
    n_data_points = len(_flatten_combined_data(data))
    if covariance.shape != (n_data_points, n_data_points):
        raise ValueError(
            "covariance must match either all data points or selected data points."
        )
    return covariance[np.ix_(selected_indices, selected_indices)]


def _selected_combined_inverse_cholesky_covariance_matrix(
    data: CombinedBootstrapDataMap,
    selected_data: CombinedBootstrapDataMap,
    selected_indices: np.ndarray,
    covariance: DataCovariance,
    regularization: MatrixRegularization | None,
    condition_number_threshold: float,
) -> np.ndarray:
    n_selected_points = len(_flatten_combined_data(selected_data))
    if covariance.n_data_points == n_selected_points:
        mask = None
    else:
        n_data_points = len(_flatten_combined_data(data))
        if covariance.n_data_points != n_data_points:
            raise ValueError(
                "covariance must match either all data points or selected "
                "data points."
            )
        mask = selected_indices
    return covariance.inverse_cholesky_covariance_matrix(
        mask,
        regularization=regularization,
        condition_number_threshold=condition_number_threshold,
    )


def _flatten_combined_data(data: CombinedBootstrapDataMap) -> list[BootstrapData]:
    return [
        value
        for data_points in data.values()
        for value in data_points.values()
    ]


def _flatten_mapping_values(values: Mapping[DataSetKey, np.ndarray]) -> np.ndarray:
    return np.concatenate(
        [
            np.asarray(current_values, dtype=float).reshape(-1)
            for current_values in values.values()
        ]
    )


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
    covariance: np.ndarray | DataCovariance | None,
) -> np.ndarray:
    if covariance is None:
        return covariance_matrix(list(selected_data.values()))
    if isinstance(covariance, DataCovariance):
        if covariance.n_data_points == len(selected_data):
            return covariance.covariance_matrix()
        n_data_points = len(data)
        if covariance.n_data_points != n_data_points:
            raise ValueError(
                "covariance must match either all data points or selected data points."
            )
        return covariance.covariance_matrix(selected_indices)
    covariance = np.asarray(covariance, dtype=float)
    n_data_points = len(data)
    if covariance.shape == (len(selected_data), len(selected_data)):
        return covariance
    if covariance.shape != (n_data_points, n_data_points):
        raise ValueError(
            "covariance must match either all data points or selected data points."
        )
    return covariance[np.ix_(selected_indices, selected_indices)]


def _selected_inverse_cholesky_covariance_matrix(
    data: Mapping[float | int, BootstrapData],
    selected_data: Mapping[float | int, BootstrapData],
    selected_indices: np.ndarray,
    covariance: DataCovariance,
    regularization: MatrixRegularization | None,
    condition_number_threshold: float,
) -> np.ndarray:
    if covariance.n_data_points == len(selected_data):
        mask = None
    else:
        n_data_points = len(data)
        if covariance.n_data_points != n_data_points:
            raise ValueError(
                "covariance must match either all data points or selected "
                "data points."
            )
        mask = selected_indices
    return covariance.inverse_cholesky_covariance_matrix(
        mask,
        regularization=regularization,
        condition_number_threshold=condition_number_threshold,
    )


def _validate_optional_mapping_keys(
    data: Mapping[DataSetKey, object],
    values: Mapping[DataSetKey, object] | None,
    name: str,
) -> None:
    if values is None:
        return
    unknown_keys = set(values) - set(data)
    if unknown_keys:
        raise ValueError(f"{name} contains unknown data-set keys: {unknown_keys!r}.")


def _fit_range_from_coordinates(
    coordinates: np.ndarray,
    fit_range: FitRange | None,
) -> FitRange:
    if fit_range is not None:
        return fit_range
    return FitRange(
        lower=coordinates[0].item()
        if hasattr(coordinates[0], "item")
        else coordinates[0],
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
