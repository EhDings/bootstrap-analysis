import numpy as np
import pytest

from bootstrap_analysis import (
    BootstrapData,
    Chi2,
    CombinedCorrelatedChi2Residuals,
    CombinedFitResultWithData,
    CombinedFitScanResultWithData,
    FitRange,
    FitResultWithData,
    FitScanResultWithData,
    GaussianPriors,
    SingleDataSetChi2,
    UncorrelatedChi2Residuals,
    combined_fit_scan,
    covariance_matrix,
    direct_fit,
    direct_combined_fit,
    fit_scan,
    full_combined_fit,
    full_fit,
)


def linear_ansatz(parameters, coordinates):
    return parameters[0] + parameters[1] * coordinates


def shifted_linear_ansatz(parameters, coordinates):
    return parameters[0] + parameters[2] * coordinates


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


def make_combined_data() -> dict[str, dict[int, BootstrapData]]:
    rng = np.random.default_rng(2468)
    n_configurations = 180
    n_bootstrap_samples = 28
    shared_noise = rng.normal(0.0, 0.03, size=n_configurations)
    data = {"left": {}, "right": {}}
    for coordinate in range(5):
        left_samples = (
            1.0
            + 2.0 * coordinate
            + shared_noise
            + rng.normal(0.0, 0.02, size=n_configurations)
        )
        right_samples = (
            1.0
            - 0.5 * coordinate
            + shared_noise
            + rng.normal(0.0, 0.02, size=n_configurations)
        )
        data["left"][coordinate] = BootstrapData.from_samples(
            left_samples,
            "ensemble-a",
            n_bootstrap_samples=n_bootstrap_samples,
            rng=1234,
        )
        data["right"][coordinate] = BootstrapData.from_samples(
            right_samples,
            "ensemble-a",
            n_bootstrap_samples=n_bootstrap_samples,
            rng=1234,
        )
    return data


def test_gaussian_priors_from_strings() -> None:
    priors = GaussianPriors.from_strings({1: "2.00(10)"})

    residuals = priors(np.array([0.0, 2.2]))

    assert residuals.shape == (1,)
    assert residuals[0] == pytest.approx(2.0)


def test_gaussian_priors_reject_invalid_covariance() -> None:
    with pytest.raises(ValueError, match="symmetric"):
        GaussianPriors(
            [1.0, 2.0],
            covariance=np.array([[1.0, 0.5], [0.0, 1.0]]),
        )

    with pytest.raises(ValueError, match="positive definite"):
        GaussianPriors(
            [1.0, 2.0],
            covariance=np.array([[1.0, 0.0], [0.0, 0.0]]),
        )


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
    assert scan.chi2_function is not None
    assert full.chi2_function is not None
    assert scan.chi2_function.ansatz is linear_ansatz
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


def test_direct_fit_runs_scan_and_full_fit() -> None:
    data = make_linear_data()

    result = direct_fit(
        data,
        linear_ansatz,
        n_parameters=2,
        parameter_labels={0: "offset", 1: "slope"},
    )

    assert result["slope"] == result[1]
    assert result[0].mean == pytest.approx(1.0, abs=0.04)
    assert result[1].mean == pytest.approx(2.0, abs=0.02)
    assert result.chi2_function is not None


def test_fit_scan_rejects_non_scalar_data_points() -> None:
    data = {
        0: BootstrapData(
            np.array([1.0, 2.0]),
            np.array([[0.9, 1.9], [1.0, 2.0], [1.1, 2.1]]),
            1,
            "ensemble-a",
        )
    }

    with pytest.raises(ValueError, match="scalar"):
        fit_scan(data, linear_ansatz, n_parameters=2)


def test_fit_scan_can_infer_parameter_count_from_ansatz() -> None:
    data = make_linear_data()

    scan = fit_scan(data, linear_ansatz)

    assert scan.n_parameters == 2
    assert scan[1] == pytest.approx(2.0, abs=0.02)


def test_prior_means_override_fresh_initial_guess(monkeypatch) -> None:
    captured_initial_guesses = []

    def fake_least_squares(residuals, initial_guess, **_kwargs):
        captured_initial_guesses.append(np.asarray(initial_guess, dtype=float))
        return scipy_optimize_result(initial_guess)

    monkeypatch.setattr(
        "bootstrap_analysis.fits.scipy.optimize.least_squares",
        fake_least_squares,
    )

    fit_scan(
        make_linear_data(),
        linear_ansatz,
        initial_guess=[10.0, 10.0],
        priors={1: "2.0(1)"},
    )

    assert captured_initial_guesses[0][0] == pytest.approx(10.0)
    assert captured_initial_guesses[0][1] == pytest.approx(2.0)


def test_fit_scan_uses_lm_as_default_minimizer(monkeypatch) -> None:
    captured_options = []

    def fake_least_squares(residuals, initial_guess, **kwargs):
        captured_options.append(kwargs)
        return scipy_optimize_result(initial_guess)

    monkeypatch.setattr(
        "bootstrap_analysis.fits.scipy.optimize.least_squares",
        fake_least_squares,
    )

    fit_scan(make_linear_data(), linear_ansatz, n_parameters=2)

    assert captured_options[0]["method"] == "lm"


def test_fit_scan_allows_minimizer_override(monkeypatch) -> None:
    captured_options = []

    def fake_least_squares(residuals, initial_guess, **kwargs):
        captured_options.append(kwargs)
        return scipy_optimize_result(initial_guess)

    monkeypatch.setattr(
        "bootstrap_analysis.fits.scipy.optimize.least_squares",
        fake_least_squares,
    )

    fit_scan(
        make_linear_data(),
        linear_ansatz,
        n_parameters=2,
        optimizer_options={"method": "trf"},
    )

    assert captured_options[0]["method"] == "trf"


def scipy_optimize_result(parameters):
    from scipy.optimize import OptimizeResult

    return OptimizeResult(
        x=np.asarray(parameters, dtype=float),
        success=True,
        message="test optimizer",
    )


def test_combined_fit_scan_masks_full_covariance_matrix() -> None:
    data = make_combined_data()
    flat_data = list(data["left"].values()) + list(data["right"].values())
    covariance = covariance_matrix(flat_data)
    fit_ranges = {
        "left": FitRange(1, 4),
        "right": FitRange(0, 3),
    }

    scan = combined_fit_scan(
        data,
        {"left": linear_ansatz, "right": shifted_linear_ansatz},
        initial_guess=[0.8, 1.8, -0.4],
        correlated=True,
        fit_ranges=fit_ranges,
        covariance=covariance,
        parameter_labels={0: "offset", 1: "left_slope", 2: "right_slope"},
        with_data=True,
    )

    assert isinstance(scan, CombinedFitScanResultWithData)
    assert scan["offset"] == pytest.approx(1.0, abs=0.03)
    assert scan["left_slope"] == pytest.approx(2.0, abs=0.02)
    assert scan["right_slope"] == pytest.approx(-0.5, abs=0.02)
    assert scan.covariance.shape == (8, 8)
    assert scan.chi2_function.fit_ranges == {
        "left": (1, 4),
        "right": (0, 3),
    }


def test_combined_fit_scan_rejects_unknown_fit_range_keys() -> None:
    data = make_combined_data()

    with pytest.raises(ValueError, match="unknown data-set keys"):
        combined_fit_scan(
            data,
            {"left": linear_ansatz, "right": shifted_linear_ansatz},
            n_parameters=3,
            fit_ranges={"lef": FitRange(0, 4)},
        )


def test_full_combined_fit_and_direct_combined_fit() -> None:
    data = make_combined_data()
    ansaetze = {"left": linear_ansatz, "right": shifted_linear_ansatz}
    scan = combined_fit_scan(
        data,
        ansaetze,
        n_parameters=3,
        parameter_labels={0: "offset", 1: "left_slope", 2: "right_slope"},
    )

    full = full_combined_fit(data, scan, with_data=True)
    direct = direct_combined_fit(
        data,
        ansaetze,
        n_parameters=3,
        parameter_labels={0: "offset", 1: "left_slope", 2: "right_slope"},
    )

    assert isinstance(full, CombinedFitResultWithData)
    assert full["offset"].mean == pytest.approx(1.0, abs=0.03)
    assert full["left_slope"].mean == pytest.approx(2.0, abs=0.02)
    assert full["right_slope"].mean == pytest.approx(-0.5, abs=0.02)
    assert direct["right_slope"].mean == pytest.approx(full["right_slope"].mean)
    assert full.chi2_function is not None
    assert len(list(full)) == 3


def test_combined_fit_scan_uses_lm_as_default_minimizer(monkeypatch) -> None:
    captured_options = []

    def fake_least_squares(residuals, initial_guess, **kwargs):
        captured_options.append(kwargs)
        return scipy_optimize_result(initial_guess)

    monkeypatch.setattr(
        "bootstrap_analysis.fits.scipy.optimize.least_squares",
        fake_least_squares,
    )

    combined_fit_scan(
        make_combined_data(),
        {"left": linear_ansatz, "right": shifted_linear_ansatz},
        n_parameters=3,
    )

    assert captured_options[0]["method"] == "lm"
