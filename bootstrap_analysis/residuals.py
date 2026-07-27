"""Chi-square residual functors."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from bootstrap_analysis.priors import GaussianPriors


Ansatz = Callable[[Sequence[float] | np.ndarray, Any], float | np.ndarray]
FitRangeByKey = Mapping[object, tuple[float | int, float | int]]


@dataclass
class UncorrelatedChi2Residuals:
    """Whitened residuals using only pointwise variances."""

    ansatz: Ansatz
    coordinates: np.ndarray
    center_values: np.ndarray
    inverse_variances: np.ndarray
    n_parameters: int
    parameter_labels: Mapping[int, object] | None = None
    priors: GaussianPriors | None = None
    t1: float | int | None = None
    t2: float | int | None = None

    def __post_init__(self) -> None:
        self.coordinates = np.asarray(self.coordinates)
        self.center_values = np.asarray(self.center_values, dtype=float)
        self.inverse_variances = np.asarray(self.inverse_variances, dtype=float)
        _validate_fit_arrays(self.center_values, self.inverse_variances)
        self._flat_center_values = self.center_values.reshape(-1)
        self._sqrt_inverse_variances = np.sqrt(self.inverse_variances).reshape(-1)
        _validate_n_parameters(self.n_parameters)
        if self.t1 is None:
            self.t1 = float(np.min(self.coordinates))
        if self.t2 is None:
            self.t2 = float(np.max(self.coordinates))

    @property
    def n_data_points(self) -> int:
        return self._flat_center_values.size

    @property
    def n_priors(self) -> int:
        return 0 if self.priors is None else self.priors.n_priors

    @property
    def n_degrees_of_freedom(self) -> int:
        return self.n_data_points + self.n_priors - self.n_parameters

    def __call__(self, parameters: Sequence[float] | np.ndarray) -> np.ndarray:
        residuals = (
            np.asarray(self.ansatz(parameters, self.coordinates), dtype=float)
            - self.center_values
        ).reshape(-1)
        residuals = residuals * self._sqrt_inverse_variances
        return _append_prior_residuals(residuals, self.priors, parameters)


@dataclass
class CorrelatedChi2Residuals:
    """Whitened residuals using an inverse Cholesky covariance factor."""

    ansatz: Ansatz
    coordinates: np.ndarray
    center_values: np.ndarray
    inverse_cholesky_covariance: np.ndarray
    n_parameters: int
    parameter_labels: Mapping[int, object] | None = None
    priors: GaussianPriors | None = None
    t1: float | int | None = None
    t2: float | int | None = None

    def __post_init__(self) -> None:
        self.coordinates = np.asarray(self.coordinates)
        self.center_values = np.asarray(self.center_values, dtype=float).reshape(-1)
        self._flat_center_values = self.center_values
        self.inverse_cholesky_covariance = np.asarray(
            self.inverse_cholesky_covariance,
            dtype=float,
        )
        _validate_inverse_cholesky(
            self.inverse_cholesky_covariance,
            self.center_values.size,
        )
        _validate_n_parameters(self.n_parameters)
        if self.t1 is None:
            self.t1 = float(np.min(self.coordinates))
        if self.t2 is None:
            self.t2 = float(np.max(self.coordinates))

    @property
    def n_data_points(self) -> int:
        return self._flat_center_values.size

    @property
    def n_priors(self) -> int:
        return 0 if self.priors is None else self.priors.n_priors

    @property
    def n_degrees_of_freedom(self) -> int:
        return self.n_data_points + self.n_priors - self.n_parameters

    def __call__(self, parameters: Sequence[float] | np.ndarray) -> np.ndarray:
        residuals = (
            np.asarray(
                self.ansatz(parameters, self.coordinates),
                dtype=float,
            ).reshape(-1)
            - self._flat_center_values
        )
        residuals = self.inverse_cholesky_covariance @ residuals
        return _append_prior_residuals(residuals, self.priors, parameters)


@dataclass
class CombinedUncorrelatedChi2Residuals:
    """Uncorrelated residuals for a combined fit over several data sets."""

    ansaetze: Mapping[object, Ansatz]
    coordinates: Mapping[object, np.ndarray]
    center_values: Mapping[object, np.ndarray]
    inverse_variances: Mapping[object, np.ndarray]
    n_parameters: int
    parameter_labels: Mapping[int, object] | None = None
    priors: GaussianPriors | None = None
    fit_ranges: FitRangeByKey | None = None

    def __post_init__(self) -> None:
        _validate_mapping_keys(self.ansaetze, self.coordinates, self.center_values)
        _validate_mapping_keys(self.ansaetze, self.inverse_variances)
        _validate_n_parameters(self.n_parameters)
        self.ansaetze = dict(self.ansaetze)
        self.coordinates = {
            key: np.asarray(self.coordinates[key])
            for key in self.ansaetze
        }
        self.center_values = {
            key: np.asarray(self.center_values[key], dtype=float).reshape(-1)
            for key in self.ansaetze
        }
        self.inverse_variances = {
            key: np.asarray(self.inverse_variances[key], dtype=float).reshape(-1)
            for key in self.ansaetze
        }
        for key in self.ansaetze:
            _validate_fit_arrays(self.center_values[key], self.inverse_variances[key])
        self._keys = tuple(self.ansaetze)
        self._slices = _combined_slices(self.center_values, self._keys)
        self._n_data_points = sum(
            current_slice.stop - current_slice.start
            for current_slice in self._slices.values()
        )
        self._flat_center_values = _flatten_keyed_arrays(
            self.center_values,
            self._keys,
            self._n_data_points,
        )
        self._sqrt_inverse_variances = np.sqrt(
            _flatten_keyed_arrays(
                self.inverse_variances,
                self._keys,
                self._n_data_points,
            )
        )
        self.fit_ranges = _normalize_fit_ranges(self.coordinates, self.fit_ranges)

    @property
    def n_data_points(self) -> int:
        return self._n_data_points

    @property
    def n_priors(self) -> int:
        return 0 if self.priors is None else self.priors.n_priors

    @property
    def n_degrees_of_freedom(self) -> int:
        return self.n_data_points + self.n_priors - self.n_parameters

    def __call__(self, parameters: Sequence[float] | np.ndarray) -> np.ndarray:
        residuals = _combined_model_values(
            self.ansaetze,
            self.coordinates,
            parameters,
            self._keys,
            self._slices,
            self._n_data_points,
        )
        residuals = (
            residuals - self._flat_center_values
        ) * self._sqrt_inverse_variances
        return _append_prior_residuals(residuals, self.priors, parameters)


@dataclass
class CombinedCorrelatedChi2Residuals:
    """Correlated residuals for a combined fit over several data sets."""

    ansaetze: Mapping[object, Ansatz]
    coordinates: Mapping[object, np.ndarray]
    center_values: Mapping[object, np.ndarray]
    inverse_cholesky_covariance: np.ndarray
    n_parameters: int
    parameter_labels: Mapping[int, object] | None = None
    priors: GaussianPriors | None = None
    fit_ranges: FitRangeByKey | None = None

    def __post_init__(self) -> None:
        _validate_mapping_keys(self.ansaetze, self.coordinates, self.center_values)
        _validate_n_parameters(self.n_parameters)
        self.ansaetze = dict(self.ansaetze)
        self.coordinates = {
            key: np.asarray(self.coordinates[key])
            for key in self.ansaetze
        }
        self.center_values = {
            key: np.asarray(self.center_values[key], dtype=float).reshape(-1)
            for key in self.ansaetze
        }
        for values in self.center_values.values():
            _validate_center_values(values)
        self._keys = tuple(self.ansaetze)
        self._slices = _combined_slices(self.center_values, self._keys)
        self._n_data_points = sum(
            current_slice.stop - current_slice.start
            for current_slice in self._slices.values()
        )
        self._flat_center_values = _flatten_keyed_arrays(
            self.center_values,
            self._keys,
            self._n_data_points,
        )
        self.fit_ranges = _normalize_fit_ranges(self.coordinates, self.fit_ranges)
        self.inverse_cholesky_covariance = np.asarray(
            self.inverse_cholesky_covariance,
            dtype=float,
        )
        _validate_inverse_cholesky(
            self.inverse_cholesky_covariance,
            self.n_data_points,
        )

    @property
    def n_data_points(self) -> int:
        return self._n_data_points

    @property
    def n_priors(self) -> int:
        return 0 if self.priors is None else self.priors.n_priors

    @property
    def n_degrees_of_freedom(self) -> int:
        return self.n_data_points + self.n_priors - self.n_parameters

    def __call__(self, parameters: Sequence[float] | np.ndarray) -> np.ndarray:
        residuals = _combined_model_values(
            self.ansaetze,
            self.coordinates,
            parameters,
            self._keys,
            self._slices,
            self._n_data_points,
        )
        residuals = residuals - self._flat_center_values
        residuals = self.inverse_cholesky_covariance @ residuals
        return _append_prior_residuals(residuals, self.priors, parameters)


@dataclass(frozen=True)
class Chi2:
    """Scalar chi-square wrapper around a residual functor."""

    residuals: (
        UncorrelatedChi2Residuals
        | CorrelatedChi2Residuals
        | CombinedUncorrelatedChi2Residuals
        | CombinedCorrelatedChi2Residuals
    )

    @property
    def ansatz(self) -> Ansatz | None:
        return getattr(self.residuals, "ansatz", None)

    @property
    def ansaetze(self) -> Mapping[object, Ansatz] | None:
        return getattr(self.residuals, "ansaetze", None)

    @property
    def coordinates(self) -> np.ndarray | Mapping[object, np.ndarray]:
        return self.residuals.coordinates

    @property
    def center_values(self) -> np.ndarray | Mapping[object, np.ndarray]:
        return self.residuals.center_values

    @property
    def inverse_variances(self) -> np.ndarray | Mapping[object, np.ndarray] | None:
        return getattr(self.residuals, "inverse_variances", None)

    @property
    def inverse_cholesky_covariance(self) -> np.ndarray | None:
        return getattr(self.residuals, "inverse_cholesky_covariance", None)

    @property
    def n_parameters(self) -> int:
        return self.residuals.n_parameters

    @property
    def parameter_labels(self) -> Mapping[int, object] | None:
        return self.residuals.parameter_labels

    @property
    def priors(self) -> GaussianPriors | None:
        return self.residuals.priors

    @property
    def n_priors(self) -> int:
        return self.residuals.n_priors

    @property
    def n_data_points(self) -> int:
        return self.residuals.n_data_points

    @property
    def n_degrees_of_freedom(self) -> int:
        return self.residuals.n_degrees_of_freedom

    @property
    def t1(self) -> float | int | None:
        return getattr(self.residuals, "t1", None)

    @property
    def t2(self) -> float | int | None:
        return getattr(self.residuals, "t2", None)

    @property
    def fit_range(self) -> tuple[float | int, float | int] | None:
        if self.t1 is None or self.t2 is None:
            return None
        return self.t1, self.t2

    @property
    def fit_ranges(self) -> FitRangeByKey | None:
        return getattr(self.residuals, "fit_ranges", None)

    def __call__(self, parameters: Sequence[float] | np.ndarray) -> float:
        residuals = self.residuals(parameters)
        return float(np.dot(residuals, residuals))

    def reduced_chi2(self, parameters: Sequence[float] | np.ndarray) -> float:
        if self.n_degrees_of_freedom <= 0:
            raise ValueError("number of degrees of freedom must be positive.")
        return self(parameters) / self.n_degrees_of_freedom

    def akaike_information_criterion(
        self,
        parameters: Sequence[float] | np.ndarray,
        *,
        subtract_data_count: bool = True,
    ) -> float:
        data_term = -2 * self.n_data_points if subtract_data_count else 0
        return self(parameters) + 2 * self.n_parameters + data_term


@dataclass(frozen=True)
class SingleDataSetChi2(Chi2):
    """Chi-square wrapper for one data set."""

    residuals: UncorrelatedChi2Residuals | CorrelatedChi2Residuals

    def __post_init__(self) -> None:
        if not isinstance(
            self.residuals,
            (UncorrelatedChi2Residuals, CorrelatedChi2Residuals),
        ):
            raise TypeError("SingleDataSetChi2 requires single-data-set residuals.")


@dataclass(frozen=True)
class CombinedDataSetChi2(Chi2):
    """Chi-square wrapper for combined fits over multiple data sets."""

    residuals: CombinedUncorrelatedChi2Residuals | CombinedCorrelatedChi2Residuals

    def __post_init__(self) -> None:
        if not isinstance(
            self.residuals,
            (CombinedUncorrelatedChi2Residuals, CombinedCorrelatedChi2Residuals),
        ):
            raise TypeError("CombinedDataSetChi2 requires combined residuals.")


def _append_prior_residuals(
    residuals: np.ndarray,
    priors: GaussianPriors | None,
    parameters: Sequence[float] | np.ndarray,
) -> np.ndarray:
    if priors is None:
        return residuals
    return np.concatenate([residuals, priors(parameters)])


def _combined_raw_residuals(
    ansaetze: Mapping[object, Ansatz],
    coordinates: Mapping[object, np.ndarray],
    center_values: Mapping[object, np.ndarray],
    parameters: Sequence[float] | np.ndarray,
) -> np.ndarray:
    residuals = []
    for key, ansatz in ansaetze.items():
        current_center_values = np.asarray(center_values[key], dtype=float).reshape(-1)
        values = np.asarray(
            ansatz(parameters, coordinates[key]),
            dtype=float,
        ).reshape(-1)
        if values.shape != current_center_values.shape:
            raise ValueError("ansatz output shape must match center values.")
        residuals.append(values - current_center_values)
    return np.concatenate(residuals)


def _combined_model_values(
    ansaetze: Mapping[object, Ansatz],
    coordinates: Mapping[object, np.ndarray],
    parameters: Sequence[float] | np.ndarray,
    keys: tuple[object, ...],
    slices: Mapping[object, slice],
    n_data_points: int,
) -> np.ndarray:
    values = np.empty(n_data_points, dtype=float)
    for key in keys:
        current_values = np.asarray(
            ansaetze[key](parameters, coordinates[key]),
            dtype=float,
        ).reshape(-1)
        current_slice = slices[key]
        if current_values.size != current_slice.stop - current_slice.start:
            raise ValueError("ansatz output shape must match center values.")
        values[current_slice] = current_values
    return values


def _combined_slices(
    values: Mapping[object, np.ndarray],
    keys: tuple[object, ...],
) -> dict[object, slice]:
    slices = {}
    start = 0
    for key in keys:
        stop = start + values[key].size
        slices[key] = slice(start, stop)
        start = stop
    return slices


def _flatten_keyed_arrays(
    values: Mapping[object, np.ndarray],
    keys: tuple[object, ...],
    n_values: int,
) -> np.ndarray:
    flat_values = np.empty(n_values, dtype=float)
    start = 0
    for key in keys:
        current_values = values[key].reshape(-1)
        stop = start + current_values.size
        flat_values[start:stop] = current_values
        start = stop
    return flat_values


def _validate_fit_arrays(
    center_values: np.ndarray,
    inverse_variances: np.ndarray,
) -> None:
    if center_values.shape != inverse_variances.shape:
        raise ValueError(
            "center_values and inverse_variances must have the same shape."
        )
    _validate_center_values(center_values)
    if not np.all(np.isfinite(inverse_variances)):
        raise ValueError("inverse_variances must be finite.")
    if np.any(inverse_variances <= 0.0):
        raise ValueError("inverse_variances must be positive.")


def _validate_center_values(center_values: np.ndarray) -> None:
    if not np.all(np.isfinite(center_values)):
        raise ValueError("center_values must be finite.")


def _validate_inverse_cholesky(matrix: np.ndarray, n_values: int) -> None:
    if matrix.shape != (n_values, n_values):
        raise ValueError("inverse Cholesky covariance has incompatible shape.")
    if not np.all(np.isfinite(matrix)):
        raise ValueError("inverse Cholesky covariance must be finite.")


def _validate_n_parameters(n_parameters: int) -> None:
    if not isinstance(n_parameters, int):
        raise TypeError("n_parameters must be an integer.")
    if n_parameters < 1:
        raise ValueError("n_parameters must be positive.")


def _validate_mapping_keys(reference: Mapping, *others: Mapping) -> None:
    reference_keys = set(reference)
    for values in others:
        if set(values) != reference_keys:
            raise ValueError("combined-fit mappings must have matching keys.")


def _normalize_fit_ranges(
    coordinates: Mapping[object, np.ndarray],
    fit_ranges: FitRangeByKey | None,
) -> dict[object, tuple[float | int, float | int]]:
    if fit_ranges is not None:
        _validate_mapping_keys(coordinates, fit_ranges)
        return dict(fit_ranges)
    return {
        key: _coordinate_range(np.asarray(values))
        for key, values in coordinates.items()
    }


def _coordinate_range(coordinates: np.ndarray) -> tuple[float | int, float | int]:
    if coordinates.size == 0:
        raise ValueError("coordinates must not be empty.")
    lower = np.min(coordinates)
    upper = np.max(coordinates)
    return _to_python_scalar(lower), _to_python_scalar(upper)


def _to_python_scalar(value):
    if hasattr(value, "item"):
        return value.item()
    return value
