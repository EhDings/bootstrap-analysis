"""Scalar collections of bootstrap data points."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass

import numpy as np

from bootstrap_analysis.bootstrap import BootstrapData
from bootstrap_analysis.covariance import MatrixRegularization
from bootstrap_analysis.covariance import correlation_matrix as compute_correlation_matrix
from bootstrap_analysis.covariance import covariance_matrix as compute_covariance_matrix


@dataclass
class BootstrapDataSet:
    """Ordered scalar bootstrap data with lazy covariance helpers."""

    _data: dict[object, BootstrapData]
    _covariance_matrix: np.ndarray | None = None
    _correlation_matrix: np.ndarray | None = None

    def __init__(self, data: Mapping[object, BootstrapData]) -> None:
        if not data:
            raise ValueError("data must not be empty.")
        ordered_keys = _ordered_keys(data)
        self._data = {key: data[key] for key in ordered_keys}
        self._validate_scalar_data()
        self._covariance_matrix = None
        self._correlation_matrix = None

    @property
    def coordinates(self) -> np.ndarray:
        return np.asarray(list(self._data.keys()))

    @property
    def means(self) -> np.ndarray:
        return np.asarray([value.mean for value in self._data.values()], dtype=float)

    @property
    def uncertainties(self) -> np.ndarray:
        return np.asarray(
            [value.uncertainty for value in self._data.values()],
            dtype=float,
        )

    @property
    def bootstrap_sample_matrix(self) -> np.ndarray:
        return np.asarray(
            [value.bootstrap_samples for value in self._data.values()],
            dtype=float,
        ).T

    @property
    def covariance(self) -> np.ndarray:
        if self._covariance_matrix is None:
            self._covariance_matrix = self.covariance_matrix()
        return self._covariance_matrix.copy()

    @property
    def correlation(self) -> np.ndarray:
        if self._correlation_matrix is None:
            self._correlation_matrix = self.correlation_matrix()
        return self._correlation_matrix.copy()

    @property
    def n_data_points(self) -> int:
        return len(self._data)

    @property
    def n_bootstrap_samples(self) -> int:
        return next(iter(self._data.values())).n_bootstrap_samples

    def covariance_matrix(
        self,
        *,
        regularization: MatrixRegularization | None = None,
        block_labels: list[object] | tuple[object, ...] | None = None,
    ) -> np.ndarray:
        return compute_covariance_matrix(
            list(self._data.values()),
            regularization=regularization,
            block_labels=block_labels,
        )

    def correlation_matrix(
        self,
        *,
        regularization: MatrixRegularization | None = None,
        block_labels: list[object] | tuple[object, ...] | None = None,
    ) -> np.ndarray:
        return compute_correlation_matrix(
            list(self._data.values()),
            regularization=regularization,
            block_labels=block_labels,
        )

    def fit_range(self, lower: object, upper: object) -> "BootstrapDataSet":
        return BootstrapDataSet(
            {
                coordinate: value
                for coordinate, value in self._data.items()
                if lower <= coordinate <= upper
            }
        )

    def as_dict(self) -> dict[object, BootstrapData]:
        return dict(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __iter__(self) -> Iterator[BootstrapData]:
        return iter(self._data.values())

    def __getitem__(self, key: object) -> BootstrapData:
        return self._data[key]

    def keys(self):
        return self._data.keys()

    def values(self):
        return self._data.values()

    def items(self):
        return self._data.items()

    def _validate_scalar_data(self) -> None:
        if not all(isinstance(value, BootstrapData) for value in self._data.values()):
            raise TypeError("all data entries must be BootstrapData.")
        if any(value.shape != () for value in self._data.values()):
            raise ValueError("BootstrapDataSet only supports scalar data points.")


def _ordered_keys(data: Mapping[object, BootstrapData]) -> list[object]:
    try:
        return sorted(data)
    except TypeError:
        return list(data)
