"""Gaussian prior residuals."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import scipy.linalg

from bootstrap_analysis.formatting import parse_value_with_uncertainty


@dataclass(frozen=True)
class GaussianPriors:
    """Whitened Gaussian prior residuals for selected fit parameters."""

    parameter_indices: tuple[int, ...]
    means: np.ndarray
    inverse_cholesky_covariance: np.ndarray

    def __init__(
        self,
        means: Sequence[float],
        *,
        uncertainties: Sequence[float] | None = None,
        covariance: np.ndarray | None = None,
        parameter_indices: Sequence[int] | None = None,
    ) -> None:
        means_array = np.asarray(means, dtype=float)
        if means_array.ndim != 1:
            raise ValueError("prior means must be one-dimensional.")
        if parameter_indices is None:
            parameter_indices = tuple(range(means_array.shape[0]))
        parameter_indices = tuple(parameter_indices)
        if len(parameter_indices) != means_array.shape[0]:
            raise ValueError("parameter_indices must match the number of priors.")
        if len(set(parameter_indices)) != len(parameter_indices):
            raise ValueError("parameter_indices must be unique.")

        covariance_matrix = _build_covariance(means_array, uncertainties, covariance)
        try:
            cholesky = np.linalg.cholesky(covariance_matrix)
        except np.linalg.LinAlgError as error:
            raise ValueError("prior covariance must be positive definite.") from error
        inverse_cholesky = scipy.linalg.solve_triangular(
            cholesky,
            np.eye(cholesky.shape[0]),
            lower=True,
        )

        object.__setattr__(self, "parameter_indices", parameter_indices)
        object.__setattr__(self, "means", means_array)
        object.__setattr__(self, "inverse_cholesky_covariance", inverse_cholesky)

    @classmethod
    def from_strings(
        cls,
        priors: Sequence[str] | Mapping[int, str],
    ) -> "GaussianPriors":
        """Build uncorrelated priors from strings such as ``1.23(4)``."""
        if isinstance(priors, Mapping):
            parameter_indices = tuple(priors.keys())
            parsed_priors = [parse_value_with_uncertainty(value) for value in priors.values()]
        else:
            parameter_indices = tuple(range(len(priors)))
            parsed_priors = [parse_value_with_uncertainty(value) for value in priors]
        means, uncertainties = zip(*parsed_priors, strict=True)
        return cls(means, uncertainties=uncertainties, parameter_indices=parameter_indices)

    @property
    def n_priors(self) -> int:
        return self.means.shape[0]

    def __call__(self, parameters: Sequence[float] | np.ndarray) -> np.ndarray:
        parameters = np.asarray(parameters, dtype=float)
        if parameters.ndim != 1:
            raise ValueError("parameters must be one-dimensional.")
        if max(self.parameter_indices, default=-1) >= parameters.shape[0]:
            raise ValueError("parameters do not contain all prior indices.")
        selected_parameters = parameters[list(self.parameter_indices)]
        return self.inverse_cholesky_covariance @ (selected_parameters - self.means)


def _build_covariance(
    means: np.ndarray,
    uncertainties: Sequence[float] | None,
    covariance: np.ndarray | None,
) -> np.ndarray:
    if uncertainties is not None and covariance is not None:
        raise ValueError("Specify either uncertainties or covariance, not both.")
    if covariance is None:
        if uncertainties is None:
            raise ValueError("Either uncertainties or covariance must be specified.")
        uncertainties = np.asarray(uncertainties, dtype=float)
        if uncertainties.shape != means.shape:
            raise ValueError("uncertainties must match prior means.")
        if np.any(uncertainties <= 0.0):
            raise ValueError("prior uncertainties must be positive.")
        covariance = np.diag(uncertainties**2)
    covariance = np.asarray(covariance, dtype=float)
    if covariance.shape != (means.shape[0], means.shape[0]):
        raise ValueError("prior covariance has incompatible shape.")
    if not np.allclose(covariance, covariance.T, atol=1.0e-12, rtol=1.0e-12):
        raise ValueError("prior covariance must be symmetric.")
    if not np.all(np.isfinite(covariance)):
        raise ValueError("prior covariance must be finite.")
    return covariance
