import numpy as np
import pytest

from bootstrap_analysis import (
    BootstrapData,
    Chi2,
    FitResultWithData,
    FitScanResultWithData,
    GaussianPriors,
    UncorrelatedChi2Residuals,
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

    assert chi2([1.0, 2.0]) == pytest.approx(0.0)
    assert chi2.akaike_information_criterion([1.0, 2.0]) == pytest.approx(0.0)
    assert chi2.akaike_information_criterion(
        [1.0, 2.0],
        subtract_data_count=False,
    ) == pytest.approx(4.0)


def test_fit_scan_and_full_fit_result_containers() -> None:
    data = make_linear_data()

    scan = fit_scan(
        data,
        linear_ansatz,
        initial_guess=[0.5, 1.5],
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
