"""Bootstrap sample container."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np

from bootstrap_analysis.binning import bin_samples
from bootstrap_analysis.formatting import format_value_with_uncertainty


SampleSetInput = str | Iterable[str]


@dataclass(eq=False)
class BootstrapData:
    """Central value and bootstrap replicas of one scalar or array quantity."""

    _mean: np.ndarray
    _bootstrap_samples: np.ndarray
    _bin_size: int
    _sample_set_ids: tuple[str, ...]
    _uncertainty: np.ndarray | None

    __array_priority__ = 1000

    def __init__(
        self,
        mean: float | np.ndarray,
        bootstrap_samples: np.ndarray,
        bin_size: int,
        sample_set_id: SampleSetInput,
    ) -> None:
        self._mean = _as_float_array(mean, "mean")
        self._bootstrap_samples = _as_float_array(
            bootstrap_samples, "bootstrap_samples"
        )
        self._bin_size = _validate_bin_size(bin_size)
        self._sample_set_ids = _normalize_sample_set_ids(sample_set_id)
        self._uncertainty = None
        self._validate_shape()

    @classmethod
    def from_samples(
        cls,
        samples: np.ndarray,
        sample_set_id: SampleSetInput,
        *,
        bin_size: int = 1,
        n_bootstrap_samples: int = 500,
        rng: int | np.random.Generator = 1234,
        correct_bias: bool = False,
    ) -> "BootstrapData":
        """Create bootstrap replicas by resampling binned original samples."""
        if not isinstance(n_bootstrap_samples, int):
            raise TypeError("n_bootstrap_samples must be an integer.")
        if n_bootstrap_samples < 2:
            raise ValueError("n_bootstrap_samples must be at least two.")

        binned_samples = bin_samples(samples, bin_size=bin_size, axis=0)
        generator = np.random.default_rng(rng)
        sample_indices = generator.integers(
            0,
            binned_samples.shape[0],
            size=(n_bootstrap_samples, binned_samples.shape[0]),
        )
        bootstrap_samples = binned_samples[sample_indices].mean(axis=1)
        mean = binned_samples.mean(axis=0)
        if correct_bias:
            mean = 2.0 * mean - bootstrap_samples.mean(axis=0)
        return cls(mean, bootstrap_samples, bin_size, sample_set_id)

    @property
    def mean(self) -> float | np.ndarray:
        return _to_scalar_if_possible(self._mean)

    @property
    def uncertainty(self) -> float | np.ndarray:
        if self._uncertainty is None:
            self._uncertainty = np.sqrt(
                np.var(self.bootstrap_samples, axis=0, ddof=1)
            )
        return _to_scalar_if_possible(self._uncertainty)

    @property
    def variance(self) -> float | np.ndarray:
        return _to_scalar_if_possible(np.asarray(self.uncertainty) ** 2)

    @property
    def bootstrap_samples(self) -> np.ndarray:
        return self._bootstrap_samples.copy()

    @property
    def bin_size(self) -> int:
        return self._bin_size

    @property
    def sample_set_id(self) -> str | tuple[str, ...]:
        if len(self._sample_set_ids) == 1:
            return self._sample_set_ids[0]
        return self._sample_set_ids

    @property
    def sample_set_ids(self) -> tuple[str, ...]:
        return self._sample_set_ids

    @property
    def n_bootstrap_samples(self) -> int:
        return self._bootstrap_samples.shape[0]

    @property
    def shape(self) -> tuple[int, ...]:
        return self._mean.shape

    @property
    def ndim(self) -> int:
        return self._mean.ndim

    @property
    def size(self) -> int:
        return self._mean.size

    def copy(self) -> "BootstrapData":
        return BootstrapData(
            self._mean.copy(),
            self._bootstrap_samples.copy(),
            self.bin_size,
            self.sample_set_ids,
        )

    def isfinite(self) -> bool | np.ndarray:
        return _to_scalar_if_possible(
            np.isfinite(self._mean)
            & np.all(np.isfinite(self._bootstrap_samples), axis=0)
        )

    def isnan(self) -> bool | np.ndarray:
        return _to_scalar_if_possible(
            np.isnan(self._mean) | np.any(np.isnan(self._bootstrap_samples), axis=0)
        )

    def isinf(self) -> bool | np.ndarray:
        return _to_scalar_if_possible(
            np.isinf(self._mean) | np.any(np.isinf(self._bootstrap_samples), axis=0)
        )

    def __array__(self, dtype: Any = None) -> np.ndarray:
        return np.asarray(self._mean, dtype=dtype)

    def __array_ufunc__(self, ufunc: np.ufunc, method: str, *inputs, **kwargs):
        if method != "__call__" or kwargs.get("out") is not None:
            return NotImplemented

        bootstrap_inputs = [value for value in inputs if isinstance(value, BootstrapData)]
        _validate_operation_compatibility(bootstrap_inputs)

        mean_inputs = [
            value._mean if isinstance(value, BootstrapData) else value
            for value in inputs
        ]
        sample_inputs = [
            value._bootstrap_samples if isinstance(value, BootstrapData) else value
            for value in inputs
        ]
        mean_result = ufunc(*mean_inputs, **kwargs)
        sample_result = ufunc(*sample_inputs, **kwargs)

        if np.asarray(mean_result).dtype == bool:
            return _boolean_ufunc_result(ufunc, mean_result, sample_result)

        return BootstrapData(
            mean_result,
            sample_result,
            bootstrap_inputs[0].bin_size,
            _union_sample_set_ids(bootstrap_inputs),
        )

    def __getitem__(self, key) -> "BootstrapData":
        sample_key = key if isinstance(key, tuple) else (key,)
        return BootstrapData(
            self._mean[key],
            self._bootstrap_samples[(slice(None), *sample_key)],
            self.bin_size,
            self.sample_set_ids,
        )

    def __iter__(self):
        if self.ndim == 0:
            raise TypeError("scalar BootstrapData is not iterable.")
        for index in range(self.shape[0]):
            yield self[index]

    def __len__(self) -> int:
        if self.ndim == 0:
            raise TypeError("scalar BootstrapData has no len().")
        return self.shape[0]

    def __repr__(self) -> str:
        return f"BootstrapData(mean={self.mean!r}, uncertainty={self.uncertainty!r})"

    def __str__(self) -> str:
        if self.shape != ():
            return repr(self)
        return format_value_with_uncertainty(float(self.mean), float(self.uncertainty))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BootstrapData):
            return bool(np.array_equal(self._mean, other))
        return (
            self.bin_size == other.bin_size
            and self.sample_set_ids == other.sample_set_ids
            and np.array_equal(self._mean, other._mean)
            and np.array_equal(self._bootstrap_samples, other._bootstrap_samples)
        )

    def __ne__(self, other: object) -> bool:
        return not self == other

    def __lt__(self, other):
        return self._comparison(np.less, other)

    def __le__(self, other):
        return self._comparison(np.less_equal, other)

    def __gt__(self, other):
        return self._comparison(np.greater, other)

    def __ge__(self, other):
        return self._comparison(np.greater_equal, other)

    def __neg__(self) -> "BootstrapData":
        return np.negative(self)

    def __pos__(self) -> "BootstrapData":
        return np.positive(self)

    def __abs__(self) -> "BootstrapData":
        return np.absolute(self)

    def __add__(self, other):
        return np.add(self, other)

    def __radd__(self, other):
        return np.add(other, self)

    def __sub__(self, other):
        return np.subtract(self, other)

    def __rsub__(self, other):
        return np.subtract(other, self)

    def __mul__(self, other):
        return np.multiply(self, other)

    def __rmul__(self, other):
        return np.multiply(other, self)

    def __truediv__(self, other):
        return np.true_divide(self, other)

    def __rtruediv__(self, other):
        return np.true_divide(other, self)

    def __pow__(self, other):
        return np.power(self, other)

    def __rpow__(self, other):
        return np.power(other, self)

    def _validate_shape(self) -> None:
        if self._bootstrap_samples.ndim < 1:
            raise ValueError("bootstrap_samples must have a bootstrap axis.")
        if self._bootstrap_samples.shape[0] < 2:
            raise ValueError("at least two bootstrap samples are required.")
        if self._bootstrap_samples.shape[1:] != self._mean.shape:
            raise ValueError(
                "bootstrap_samples shape after the bootstrap axis must match mean."
            )
        if not np.all(np.isfinite(self._mean)):
            raise ValueError("mean must be finite.")
        if not np.all(np.isfinite(self._bootstrap_samples)):
            raise ValueError("bootstrap_samples must be finite.")

    def _comparison(self, ufunc: np.ufunc, other):
        other_mean = other._mean if isinstance(other, BootstrapData) else other
        return _to_scalar_if_possible(ufunc(self._mean, other_mean))


def _as_float_array(value, name: str) -> np.ndarray:
    try:
        return np.asarray(value, dtype=float)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be convertible to a float array.") from error


def _validate_bin_size(bin_size: int) -> int:
    if not isinstance(bin_size, int):
        raise TypeError("bin_size must be an integer.")
    if bin_size < 1:
        raise ValueError("bin_size must be positive.")
    return bin_size


def _normalize_sample_set_ids(sample_set_id: SampleSetInput) -> tuple[str, ...]:
    if isinstance(sample_set_id, str):
        sample_set_ids = (sample_set_id,)
    else:
        sample_set_ids = tuple(sample_set_id)
    if not sample_set_ids:
        raise ValueError("sample_set_id must not be empty.")
    if not all(isinstance(value, str) and value for value in sample_set_ids):
        raise TypeError("sample_set_id entries must be non-empty strings.")
    return tuple(dict.fromkeys(sample_set_ids))


def _validate_operation_compatibility(values: list[BootstrapData]) -> None:
    if not values:
        return

    n_bootstrap_samples = values[0].n_bootstrap_samples
    bin_size = values[0].bin_size
    for value in values[1:]:
        if value.n_bootstrap_samples != n_bootstrap_samples:
            raise ValueError("bootstrap sample counts must agree.")
        if value.bin_size != bin_size:
            raise ValueError("bin sizes must agree for paired bootstrap arithmetic.")

    sample_sets = [set(value.sample_set_ids) for value in values]
    union = set.union(*sample_sets)
    if not any(sample_set == union for sample_set in sample_sets):
        raise ValueError(
            "paired arithmetic requires a common sample space; direct arithmetic "
            "between disjoint sample sets is ambiguous."
        )


def _union_sample_set_ids(values: list[BootstrapData]) -> tuple[str, ...]:
    sample_set_ids: list[str] = []
    for value in values:
        for sample_set_id in value.sample_set_ids:
            if sample_set_id not in sample_set_ids:
                sample_set_ids.append(sample_set_id)
    return tuple(sample_set_ids)


def _boolean_ufunc_result(
    ufunc: np.ufunc,
    mean_result: np.ndarray,
    sample_result: np.ndarray,
) -> bool | np.ndarray:
    if ufunc is np.isfinite:
        output = np.asarray(mean_result) & np.all(sample_result, axis=0)
    elif ufunc in (np.isnan, np.isinf):
        output = np.asarray(mean_result) | np.any(sample_result, axis=0)
    else:
        output = mean_result
    return _to_scalar_if_possible(output)


def _to_scalar_if_possible(value):
    value = np.asarray(value)
    if value.shape == ():
        return value.item()
    return value.copy()
