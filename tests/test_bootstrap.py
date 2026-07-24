import numpy as np
import pytest

from bootstrap_analysis import (
    BootstrapData,
    BootstrapResampler,
    BootstrapRng,
    bin_samples,
    covariance,
)


def test_bin_samples_discards_remainder() -> None:
    samples = np.arange(10.0)

    assert np.array_equal(bin_samples(samples, bin_size=3), np.array([1.0, 4.0, 7.0]))


def test_bootstrap_from_samples_is_reproducible() -> None:
    samples = np.arange(20.0)

    first = BootstrapData.from_samples(
        samples,
        "ensemble-a",
        n_bootstrap_samples=25,
        rng=1234,
    )
    second = BootstrapData.from_samples(
        samples,
        "ensemble-a",
        n_bootstrap_samples=25,
        rng=1234,
    )

    assert first == second
    assert first.n_bootstrap_samples == 25
    assert first.mean == pytest.approx(9.5)


def test_bootstrap_from_samples_with_live_generator_advances_state() -> None:
    samples = np.arange(20.0)
    rng = np.random.default_rng(1234)

    first = BootstrapData.from_samples(
        samples,
        "ensemble-a",
        n_bootstrap_samples=25,
        rng=rng,
    )
    second = BootstrapData.from_samples(
        samples,
        "ensemble-a",
        n_bootstrap_samples=25,
        rng=rng,
    )

    assert first.mean == second.mean
    assert not np.array_equal(first.bootstrap_samples, second.bootstrap_samples)


def test_bootstrap_from_samples_supports_mt19937_and_chunking() -> None:
    samples = np.arange(100.0)

    data = BootstrapData.from_samples(
        samples,
        "ensemble-a",
        n_bootstrap_samples=12,
        rng=1234,
        rng_engine=BootstrapRng.MT19937,
        max_index_batch_size=250,
    )

    assert data.bootstrap_samples.shape == (12,)
    assert np.isfinite(data.uncertainty)


def test_bootstrap_resampler_preserves_component_correlations() -> None:
    base_samples = np.arange(30.0)
    samples = np.column_stack([base_samples, 2.0 * base_samples + 5.0])
    data = BootstrapData.from_samples(
        samples,
        "ensemble-a",
        n_bootstrap_samples=20,
        rng=1234,
    )

    assert np.allclose(
        data.bootstrap_samples[:, 1],
        2.0 * data.bootstrap_samples[:, 0] + 5.0,
    )


def test_bootstrap_resampler_can_be_reused_for_separate_data_points() -> None:
    samples = np.arange(30.0)
    resampler = BootstrapResampler(
        n_samples=samples.shape[0],
        n_bootstrap_samples=20,
        rng=1234,
    )

    first = BootstrapData.from_samples(samples, "ensemble-a", resampler=resampler)
    second = BootstrapData.from_samples(2.0 * samples + 5.0, "ensemble-a", resampler=resampler)

    assert np.allclose(
        second.bootstrap_samples,
        2.0 * first.bootstrap_samples + 5.0,
    )


def test_bootstrap_resampler_reuse_preserves_binned_correlations() -> None:
    samples = np.arange(30.0)
    resampler = BootstrapResampler(
        n_samples=15,
        n_bootstrap_samples=20,
        rng=1234,
    )

    first = BootstrapData.from_samples(
        samples,
        "ensemble-a",
        bin_size=2,
        resampler=resampler,
    )
    second = BootstrapData.from_samples(
        3.0 * samples - 2.0,
        "ensemble-a",
        bin_size=2,
        resampler=resampler,
    )

    assert np.allclose(
        second.bootstrap_samples,
        3.0 * first.bootstrap_samples - 2.0,
    )


def test_bootstrap_resampler_validates_binned_sample_count() -> None:
    samples = np.arange(30.0)
    resampler = BootstrapResampler(
        n_samples=30,
        n_bootstrap_samples=20,
        rng=1234,
    )

    with pytest.raises(ValueError, match="resampler n_samples"):
        BootstrapData.from_samples(
            samples,
            "ensemble-a",
            bin_size=2,
            resampler=resampler,
        )


def test_bootstrap_data_supports_numpy_array_values() -> None:
    mean = np.array([1.0, 2.0])
    replicas = np.array([[0.9, 2.1], [1.1, 1.9], [1.0, 2.0]])
    data = BootstrapData(mean, replicas, 1, "ensemble-a")

    transformed = np.exp(data + np.array([1.0, -1.0]))

    assert isinstance(transformed, BootstrapData)
    assert np.allclose(transformed.mean, np.exp([2.0, 1.0]))
    assert transformed.bootstrap_samples.shape == (3, 2)
    assert np.all(np.isfinite(transformed))


def test_bootstrap_data_percentile_diagnostics() -> None:
    data = BootstrapData(2.0, np.array([1.0, 2.0, 3.0]), 1, "ensemble-a")

    assert data.median == pytest.approx(2.0)
    assert data.percentile(0.0) == pytest.approx(1.0)
    assert data.central_interval(0.5) == pytest.approx((1.5, 2.5))
    assert data.asymmetric_uncertainty(0.5) == pytest.approx((0.5, 0.5))


def test_bootstrap_data_rejects_invalid_confidence_values() -> None:
    data = BootstrapData(2.0, np.array([1.0, 2.0, 3.0]), 1, "ensemble-a")

    with pytest.raises(ValueError, match="confidence"):
        data.central_interval(0.0)
    with pytest.raises(ValueError, match="confidence"):
        data.asymmetric_uncertainty(1.0)


def test_from_samples_rejects_nonfinite_samples() -> None:
    samples = np.array([1.0, np.nan, 2.0])

    with pytest.raises(ValueError, match="finite"):
        BootstrapData.from_samples(samples, "ensemble-a")


def test_direct_arithmetic_between_disjoint_sample_sets_is_rejected() -> None:
    left = BootstrapData(1.0, np.array([0.9, 1.0, 1.1]), 1, "ensemble-a")
    right = BootstrapData(2.0, np.array([1.9, 2.0, 2.1]), 1, "ensemble-b")

    with pytest.raises(ValueError, match="common sample space"):
        _ = left + right


def test_union_sample_space_can_be_combined_with_constituent_sample_set() -> None:
    fit_parameter = BootstrapData(
        1.0,
        np.array([0.9, 1.0, 1.1]),
        1,
        ("ensemble-a", "ensemble-b"),
    )
    ensemble_data = BootstrapData(2.0, np.array([1.9, 2.0, 2.1]), 1, "ensemble-a")

    shifted = ensemble_data - fit_parameter

    assert shifted.sample_set_ids == ("ensemble-a", "ensemble-b")
    assert shifted.mean == pytest.approx(1.0)
    assert np.allclose(shifted.bootstrap_samples, np.array([1.0, 1.0, 1.0]))


def test_covariance_between_disjoint_sample_sets_is_zero() -> None:
    left = BootstrapData(1.0, np.array([0.9, 1.0, 1.1]), 1, "ensemble-a")
    right = BootstrapData(2.0, np.array([1.8, 2.0, 2.2]), 1, "ensemble-b")

    assert covariance(left, right) == 0.0
