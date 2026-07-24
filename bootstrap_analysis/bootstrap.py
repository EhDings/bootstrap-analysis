"""Bootstrap sample container."""

from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from bootstrap_analysis.binning import bin_samples
from bootstrap_analysis.formatting import format_value_with_uncertainty


SampleSetInput = str | Iterable[str]
BinSizeInput = int | Mapping[str, int]


class BootstrapRng(Enum):
    """Supported bit generators for bootstrap resampling."""

    DEFAULT = "default"
    MT19937 = "mt19937"


@dataclass
class BootstrapResampler:
    """Reusable bootstrap index sampler for correlated data points."""

    n_samples: int
    n_bootstrap_samples: int = 500
    rng: int | np.random.Generator = 1234
    rng_engine: BootstrapRng | str = BootstrapRng.DEFAULT
    max_index_batch_size: int = 5_000_000

    def __post_init__(self) -> None:
        if not isinstance(self.n_samples, int):
            raise TypeError("n_samples must be an integer.")
        if self.n_samples < 1:
            raise ValueError("n_samples must be positive.")
        _validate_n_bootstrap_samples(self.n_bootstrap_samples)
        _validate_max_index_batch_size(self.max_index_batch_size)
        self._generator_template = _make_generator(self.rng, self.rng_engine)

    def resample(self, samples: np.ndarray) -> np.ndarray:
        samples = _as_float_array(samples, "samples")
        if samples.shape[0] != self.n_samples:
            raise ValueError("samples must match the resampler n_samples.")
        generator = copy.deepcopy(self._generator_template)
        return _generate_bootstrap_samples(
            samples,
            self.n_bootstrap_samples,
            generator,
            self.max_index_batch_size,
        )


@dataclass(eq=False)
class BootstrapData:
    """Central value and bootstrap replicas of one scalar or array quantity."""

    _mean: np.ndarray
    _bootstrap_samples: np.ndarray
    _bin_size: BinSizeInput
    _sample_set_ids: tuple[str, ...]
    _uncertainty: np.ndarray | None

    __array_priority__ = 1000

    def __init__(
        self,
        mean: float | np.ndarray,
        bootstrap_samples: np.ndarray,
        bin_size: BinSizeInput,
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
        rng_engine: BootstrapRng | str = BootstrapRng.DEFAULT,
        max_index_batch_size: int = 5_000_000,
        correct_bias: bool = False,
        resampler: BootstrapResampler | None = None,
    ) -> "BootstrapData":
        """Create bootstrap replicas by resampling binned original samples."""
        binned_samples = bin_samples(samples, bin_size=bin_size, axis=0)
        if resampler is None:
            _validate_n_bootstrap_samples(n_bootstrap_samples)
            _validate_max_index_batch_size(max_index_batch_size)
            generator = _make_generator(rng, rng_engine)
            bootstrap_samples = _generate_bootstrap_samples(
                binned_samples,
                n_bootstrap_samples,
                generator,
                max_index_batch_size,
            )
        else:
            bootstrap_samples = resampler.resample(binned_samples)
        mean = np.mean(binned_samples, axis=0, dtype=float)
        if correct_bias:
            mean = 2.0 * mean - np.mean(bootstrap_samples, axis=0, dtype=float)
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
    def median(self) -> float | np.ndarray:
        return self.percentile(50.0)

    def percentile(
        self,
        q: float | np.ndarray,
        *,
        method: str = "linear",
    ) -> float | np.ndarray:
        percentile = np.percentile(
            self._bootstrap_samples,
            q,
            axis=0,
            method=method,
        )
        return _to_scalar_if_possible(percentile)

    def central_interval(
        self,
        confidence: float = 0.682689492137,
        *,
        method: str = "linear",
    ) -> tuple[float | np.ndarray, float | np.ndarray]:
        if not 0.0 < confidence < 1.0:
            raise ValueError("confidence must lie between zero and one.")
        tail_probability = 0.5 * (1.0 - confidence)
        lower = self.percentile(100.0 * tail_probability, method=method)
        upper = self.percentile(100.0 * (1.0 - tail_probability), method=method)
        return lower, upper

    def asymmetric_uncertainty(
        self,
        confidence: float = 0.682689492137,
        *,
        method: str = "linear",
    ) -> tuple[float | np.ndarray, float | np.ndarray]:
        lower, upper = self.central_interval(confidence, method=method)
        median = np.asarray(self.median)
        lower_uncertainty = median - np.asarray(lower)
        upper_uncertainty = np.asarray(upper) - median
        return (
            _to_scalar_if_possible(lower_uncertainty),
            _to_scalar_if_possible(upper_uncertainty),
        )

    @property
    def bootstrap_samples(self) -> np.ndarray:
        return self._bootstrap_samples.copy()

    @property
    def bin_size(self) -> BinSizeInput:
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
            _combine_bin_sizes(bootstrap_inputs),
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
        if isinstance(self.mean, np.ndarray):
            values = np.array([str(value) for value in self])
            return f"BootstrapData(value={values}, sampleset={self._sample_set_ids})"
        return f"BootstrapData(value={self}, sampleset={self._sample_set_ids})"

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


def _validate_bin_size(bin_size: BinSizeInput) -> BinSizeInput:
    if isinstance(bin_size, Mapping):
        if not bin_size:
            raise ValueError("bin_size mapping must not be empty.")
        for sample_set_id, value in bin_size.items():
            if not isinstance(sample_set_id, str) or not sample_set_id:
                raise TypeError("bin_size mapping keys must be non-empty strings.")
            _validate_integer_bin_size(value)
        return dict(bin_size)
    return _validate_integer_bin_size(bin_size)


def _validate_integer_bin_size(bin_size: int) -> int:
    if not isinstance(bin_size, int):
        raise TypeError("bin_size must be an integer or mapping.")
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


def _make_generator(
    rng: int | np.random.Generator,
    rng_engine: BootstrapRng | str,
) -> np.random.Generator:
    if isinstance(rng, np.random.Generator):
        return rng
    rng_engine = BootstrapRng(rng_engine)
    if rng_engine == BootstrapRng.MT19937:
        return np.random.Generator(np.random.MT19937(rng))
    return np.random.default_rng(rng)


def _validate_n_bootstrap_samples(n_bootstrap_samples: int) -> None:
    if not isinstance(n_bootstrap_samples, int):
        raise TypeError("n_bootstrap_samples must be an integer.")
    if n_bootstrap_samples < 2:
        raise ValueError("n_bootstrap_samples must be at least two.")


def _validate_max_index_batch_size(max_index_batch_size: int) -> None:
    if not isinstance(max_index_batch_size, int):
        raise TypeError("max_index_batch_size must be an integer.")
    if max_index_batch_size < 1:
        raise ValueError("max_index_batch_size must be positive.")


def _generate_bootstrap_samples(
    samples: np.ndarray,
    n_bootstrap_samples: int,
    generator: np.random.Generator,
    max_index_batch_size: int,
) -> np.ndarray:
    bootstrap_samples = np.empty(
        (n_bootstrap_samples, *samples.shape[1:]),
        dtype=float,
    )
    samples_per_batch = max(1, max_index_batch_size // samples.shape[0])
    for start in range(0, n_bootstrap_samples, samples_per_batch):
        stop = min(start + samples_per_batch, n_bootstrap_samples)
        sample_indices = generator.integers(
            0,
            samples.shape[0],
            size=(stop - start, samples.shape[0]),
        )
        bootstrap_samples[start:stop] = np.mean(
            samples[sample_indices],
            axis=1,
            dtype=float,
        )
    return bootstrap_samples


def _validate_operation_compatibility(values: list[BootstrapData]) -> None:
    if not values:
        return

    n_bootstrap_samples = values[0].n_bootstrap_samples
    for value in values[1:]:
        if value.n_bootstrap_samples != n_bootstrap_samples:
            raise ValueError("bootstrap sample counts must agree.")

    sample_sets = [set(value.sample_set_ids) for value in values]
    union = set.union(*sample_sets)
    if not any(sample_set == union for sample_set in sample_sets):
        raise ValueError(
            "paired arithmetic requires a common sample space; direct arithmetic "
            "between disjoint sample sets is ambiguous."
        )
    _validate_bin_size_compatibility(values)


def _union_sample_set_ids(values: list[BootstrapData]) -> tuple[str, ...]:
    sample_set_ids: list[str] = []
    for value in values:
        for sample_set_id in value.sample_set_ids:
            if sample_set_id not in sample_set_ids:
                sample_set_ids.append(sample_set_id)
    return tuple(sample_set_ids)


def _validate_bin_size_compatibility(values: list[BootstrapData]) -> None:
    common_metadata: dict[str, int] = {}
    for value in values:
        for sample_set_id, bin_size in _bin_size_by_sample_set(value).items():
            if (
                sample_set_id in common_metadata
                and common_metadata[sample_set_id] != bin_size
            ):
                raise ValueError(
                    "conflicting bin sizes for paired bootstrap arithmetic."
                )
            common_metadata[sample_set_id] = bin_size


def _combine_bin_sizes(values: list[BootstrapData]) -> BinSizeInput:
    combined: dict[str, int] = {}
    for value in values:
        combined.update(_bin_size_by_sample_set(value))
    if len(set(combined.values())) == 1:
        return next(iter(combined.values()))
    return combined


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
