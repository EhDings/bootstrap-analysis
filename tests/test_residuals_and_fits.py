import numpy as np
import pytest

from bootstrap_analysis import (
    BootstrapData,
    Chi2,
    CombinedCorrelatedChi2Residuals,
    FitResultWithData,
    FitScanResultWithData,
    GaussianPriors,
    SingleDataSetChi2,
    UncorrelatedChi2Residuals,
    covariance_matrix,
    fit_scan,
    full_fit,
)


def linear_ansatz(parameters, coordinates):
    return parameters[0] + parameters[1] * coordinates


def make_linear_data() -> dict[int, BootstrapData]:
    rng = np.random.default_rng(12345)
    data = {}
    for coordinate in range(5):
        samples = 1.0 + 2.0 * coordinate + rng.normal(0.0, 0.05, size=200)
        data[coordinate] = BootstrapData.from_samples(
            samples,
            "ensemble-a",
            n_bootstrap_samples=30,
            rng=rng,
        )
    return data


def test_gaussian_priors_from_strings() -> None:
    priors = GaussianPriors.from_strings({1: "2.00(10)"})

    residuals = priors(np.array([0.0, 2.2]))

    assert residuals.shape == (1,)
    assert residuals[0] == pytest.approx(2.0)


def test_chi2_residuals_include_priors_and_aic_variant() -> None:
    residuals = UncorrelatedChi2Residuals(
        ansatz=linear_ansatz,
        coordinates=np.array([0.0, 1.0]),
        center_values=np.array([1.0, 3.0]),
        inverse_variances=np.array([4.0, 4.0]),
        n_parameters=2,
        priors=GaussianPriors.from_strings({1: "2.0(1)"}),
    )
    chi2 = Chi2(residuals)

    assert chi2.ansatz is linear_ansatz
    assert np.array_equal(chi2.coordinates, np.array([0.0, 1.0]))
    assert np.array_equal(chi2.center_values, np.array([1.0, 3.0]))
    assert np.array_equal(chi2.inverse_variances, np.array([4.0, 4.0]))
    assert chi2.parameter_labels is None
    assert chi2.priors is residuals.priors
    assert chi2.fit_range == (0.0, 1.0)
    assert chi2([1.0, 2.0]) == pytest.approx(0.0)
    assert chi2.akaike_information_criterion([1.0, 2.0]) == pytest.approx(0.0)
    assert chi2.akaike_information_criterion(
        [1.0, 2.0],
        subtract_data_count=False,
    ) == pytest.approx(4.0)


def test_fit_scan_and_full_fit_result_containers() -> None:
    data = make_linear_data()
    covariance = covariance_matrix(list(data.values()))

    scan = fit_scan(
        data,
        linear_ansatz,
        initial_guess=[0.5, 1.5],
        correlated=True,
        covariance=covariance,
        parameter_labels={0: "offset", 1: "slope"},
        with_data=True,
    )
    full = full_fit(data, scan.without_data(), with_data=True)

    assert isinstance(scan, FitScanResultWithData)
    assert isinstance(full, FitResultWithData)
    assert scan["offset"] == pytest.approx(1.0, abs=0.04)
    assert scan["slope"] == pytest.approx(2.0, abs=0.02)
    assert full["slope"].mean == pytest.approx(scan["slope"], abs=1.0e-10)
    assert len(list(full)) == 2
    assert full.without_data().parameters == full.parameters


def test_single_data_set_chi2_accepts_single_residual_type() -> None:
    residuals = UncorrelatedChi2Residuals(
        ansatz=linear_ansatz,
        coordinates=np.array([0.0, 1.0]),
        center_values=np.array([1.0, 3.0]),
        inverse_variances=np.array([4.0, 4.0]),
        n_parameters=2,
    )

    assert SingleDataSetChi2(residuals)([1.0, 2.0]) == pytest.approx(0.0)


def test_combined_correlated_residuals_use_one_global_whitening_matrix() -> None:
    residuals = CombinedCorrelatedChi2Residuals(
        ansaetze={
            "left": lambda parameters, coordinates: parameters[0] + coordinates,
            "right": lambda parameters, coordinates: parameters[1] + coordinates,
        },
        coordinates={
            "left": np.array([0.0, 1.0]),
            "right": np.array([2.0]),
        },
        center_values={
            "left": np.array([1.0, 3.0]),
            "right": np.array([4.0]),
        },
        inverse_cholesky_covariance=np.eye(3) * 2.0,
        n_parameters=2,
        fit_ranges={"left": (0, 1), "right": (2, 2)},
    )
    chi2 = Chi2(residuals)

    assert np.allclose(residuals([1.0, 2.0]), np.array([0.0, -2.0, 0.0]))
    assert chi2.inverse_cholesky_covariance.shape == (3, 3)
    assert chi2.fit_ranges == {"left": (0, 1), "right": (2, 2)}


def test_full_fit_allows_different_bin_sizes_for_distinct_sample_sets() -> None:
    rng = np.random.default_rng(4321)
    data = {
        0: BootstrapData.from_samples(
            rng.normal(1.0, 0.01, size=60),
            "ensemble-a",
            bin_size=2,
            n_bootstrap_samples=20,
            rng=123,
        ),
        1: BootstrapData.from_samples(
            rng.normal(3.0, 0.01, size=60),
            "ensemble-b",
            bin_size=3,
            n_bootstrap_samples=20,
            rng=456,
        ),
    }
    scan = fit_scan(data, linear_ansatz, initial_guess=[1.0, 2.0])

    result = full_fit(data, scan)

    assert result[0].bin_size == {"ensemble-a": 2, "ensemble-b": 3}
