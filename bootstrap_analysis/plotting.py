"""Matplotlib plotting helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from bootstrap_analysis.bootstrap import BootstrapData
from bootstrap_analysis.covariance import correlation_matrix
from bootstrap_analysis.data_sets import BootstrapDataSet


def plot_data_points(
    ax,
    data: Mapping[object, BootstrapData] | BootstrapDataSet,
    *,
    label: str | None = None,
    line_style: str = "",
    **errorbar_options,
):
    data_set = _as_data_set(data)
    options = {"fmt": "o", "capsize": 2}
    options.update(errorbar_options)
    return ax.errorbar(
        data_set.coordinates,
        data_set.means,
        yerr=data_set.uncertainties,
        label=label,
        ls=line_style,
        **options,
    )


def plot_covariance_matrix(
    ax,
    matrix: np.ndarray,
    *,
    colorbar: bool = True,
    **imshow_options,
):
    options = {"origin": "lower", "aspect": "auto"}
    options.update(imshow_options)
    image = ax.imshow(np.asarray(matrix, dtype=float), **options)
    if colorbar:
        ax.figure.colorbar(image, ax=ax)
    return image


def plot_correlation_matrix(
    ax,
    data_or_matrix: Mapping[object, BootstrapData] | BootstrapDataSet | np.ndarray,
    *,
    colorbar: bool = True,
    **imshow_options,
):
    if isinstance(data_or_matrix, np.ndarray):
        matrix = data_or_matrix
    elif isinstance(data_or_matrix, BootstrapDataSet):
        matrix = data_or_matrix.correlation
    else:
        matrix = correlation_matrix(list(_as_data_set(data_or_matrix).values()))
    options = {"vmin": -1.0, "vmax": 1.0}
    options.update(imshow_options)
    return plot_covariance_matrix(ax, matrix, colorbar=colorbar, **options)


def plot_fit_result(
    ax,
    fit_result,
    coordinates: Sequence[float] | np.ndarray,
    *,
    label: str | None = None,
    **plot_options,
):
    coordinates = np.asarray(coordinates, dtype=float)
    parameters = _parameter_means(fit_result.parameters)
    values = fit_result.ansatz(parameters, coordinates)
    return ax.plot(coordinates, values, label=label, **plot_options)


def plot_fit_band(
    ax,
    fit_result,
    coordinates: Sequence[float] | np.ndarray,
    *,
    confidence: float = 0.682689492137,
    label: str | None = None,
    **fill_options,
):
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie between zero and one.")
    coordinates = np.asarray(coordinates, dtype=float)
    parameter_samples = _parameter_sample_matrix(fit_result.parameters)
    values = np.asarray(
        [fit_result.ansatz(parameters, coordinates) for parameters in parameter_samples],
        dtype=float,
    )
    tail_probability = 0.5 * (1.0 - confidence)
    lower, upper = np.percentile(
        values,
        [100.0 * tail_probability, 100.0 * (1.0 - tail_probability)],
        axis=0,
    )
    options = {"alpha": 0.25}
    options.update(fill_options)
    return ax.fill_between(coordinates, lower, upper, label=label, **options)


def _as_data_set(
    data: Mapping[object, BootstrapData] | BootstrapDataSet,
) -> BootstrapDataSet:
    if isinstance(data, BootstrapDataSet):
        return data
    return BootstrapDataSet(data)


def _parameter_means(parameters: Mapping[int, BootstrapData]) -> np.ndarray:
    return np.asarray(
        [parameters[index].mean for index in sorted(parameters)],
        dtype=float,
    )


def _parameter_sample_matrix(parameters: Mapping[int, BootstrapData]) -> np.ndarray:
    return np.asarray(
        [parameters[index].bootstrap_samples for index in sorted(parameters)],
        dtype=float,
    ).T
