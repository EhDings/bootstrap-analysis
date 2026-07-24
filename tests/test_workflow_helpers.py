from types import SimpleNamespace

import numpy as np
import pytest

from bootstrap_analysis import (
    BootstrapData,
    BootstrapDataSet,
    FitRange,
    bin_size_scan,
    covariance_diagnostics,
    fit_parameter_correlation_matrix,
    fit_parameter_covariance_matrix,
    fit_range_scan,
    from_pyerrors,
    load_bootstrap_data,
    load_bootstrap_data_set,
    plot_correlation_matrix,
    plot_covariance_matrix,
    plot_data_points,
    plot_fit_band,
    plot_fit_result,
    save_bootstrap_data,
    save_bootstrap_data_set,
)


def linear_ansatz(parameters, coordinates):
    return parameters[0] + parameters[1] * coordinates


def make_data() -> dict[int, BootstrapData]:
    rng = np.random.default_rng(9876)
    data = {}
    for coordinate in range(5):
        samples = 1.0 + 2.0 * coordinate + rng.normal(0.0, 0.04, size=100)
        data[coordinate] = BootstrapData.from_samples(
            samples,
            "ensemble-a",
            n_bootstrap_samples=24,
            rng=1234,
        )
    return data


def test_bootstrap_data_set_lazy_covariance() -> None:
    data_set = BootstrapDataSet(make_data())

    assert np.array_equal(data_set.coordinates, np.arange(5))
    assert data_set.means.shape == (5,)
    assert data_set.uncertainties.shape == (5,)
    assert data_set.bootstrap_sample_matrix.shape == (24, 5)
    assert data_set.covariance.shape == (5, 5)
    assert data_set.correlation.shape == (5, 5)
    assert len(data_set.fit_range(1, 3)) == 3


def test_diagnostics_and_scan_helpers() -> None:
    data = make_data()
    data_set = BootstrapDataSet(data)
    diagnostics = covariance_diagnostics(data_set.covariance)
    scan_results = fit_range_scan(
        data,
        linear_ansatz,
        [FitRange(0, 3), FitRange(1, 4)],
        n_parameters=2,
    )
    bin_scan = bin_size_scan(
        np.arange(20.0),
        "ensemble-a",
        [1, 2],
        n_bootstrap_samples=12,
    )

    assert diagnostics.is_symmetric
    assert diagnostics.rank > 0
    assert len(scan_results) == 2
    assert set(bin_scan) == {1, 2}


def test_fit_parameter_covariance_helpers() -> None:
    data = make_data()
    fit_result = fit_range_scan(
        data,
        linear_ansatz,
        [FitRange(0, 4)],
        n_parameters=2,
    )[0]
    full_result = __import__("bootstrap_analysis").full_fit(data, fit_result)

    covariance = fit_parameter_covariance_matrix(full_result.parameters)
    correlation = fit_parameter_correlation_matrix(full_result.parameters)

    assert covariance.shape == (2, 2)
    assert correlation.shape == (2, 2)
    assert np.allclose(np.diag(correlation), 1.0)


def test_serialization_round_trip(tmp_path) -> None:
    data = make_data()
    point_path = tmp_path / "point.npz"
    data_set_path = tmp_path / "data_set.npz"

    save_bootstrap_data(point_path, data[0])
    loaded_point = load_bootstrap_data(point_path)
    save_bootstrap_data_set(data_set_path, BootstrapDataSet(data))
    loaded_data_set = load_bootstrap_data_set(data_set_path)

    assert loaded_point == data[0]
    assert np.allclose(loaded_data_set.means, BootstrapDataSet(data).means)


def test_serialization_round_trip_preserves_multi_sample_set_bin_sizes(tmp_path) -> None:
    data = {
        0: BootstrapData(
            1.0,
            np.array([0.9, 1.0, 1.1]),
            {"ensemble-a": 2, "ensemble-b": 3},
            ("ensemble-a", "ensemble-b"),
        ),
        1: BootstrapData(
            2.0,
            np.array([1.9, 2.0, 2.1]),
            {"ensemble-a": 2, "ensemble-b": 3},
            ("ensemble-a", "ensemble-b"),
        ),
    }
    point_path = tmp_path / "multi_point.npz"
    data_set_path = tmp_path / "multi_data_set.npz"

    save_bootstrap_data(point_path, data[0])
    loaded_point = load_bootstrap_data(point_path)
    save_bootstrap_data_set(data_set_path, BootstrapDataSet(data))
    loaded_data_set = load_bootstrap_data_set(data_set_path)

    assert loaded_point == data[0]
    assert loaded_data_set[0] == data[0]
    assert loaded_data_set[1] == data[1]


def test_from_pyerrors_uses_observable_samples() -> None:
    observable = SimpleNamespace(
        names=["ensemble-a|obs"],
        r_values={"ensemble-a|obs": np.array([1.0, 1.0, 1.0])},
        deltas={"ensemble-a|obs": np.array([-0.1, 0.0, 0.1])},
    )

    data = from_pyerrors(observable, n_bootstrap_samples=12)

    assert data.sample_set_id == "ensemble-a"
    assert data.mean == pytest.approx(1.0)


def test_plotting_helpers() -> None:
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    data = make_data()
    data_set = BootstrapDataSet(data)
    fit_result = __import__("bootstrap_analysis").direct_fit(
        data,
        linear_ansatz,
        n_parameters=2,
    )
    figure, axes = plt.subplots(2, 2)

    plot_data_points(axes[0, 0], data_set)
    plot_covariance_matrix(axes[0, 1], data_set.covariance)
    plot_correlation_matrix(axes[1, 0], data_set)
    plot_fit_result(axes[1, 1], fit_result, np.linspace(0.0, 4.0, 20))
    plot_fit_band(axes[1, 1], fit_result, np.linspace(0.0, 4.0, 20))

    assert len(figure.axes) >= 4
    plt.close(figure)
