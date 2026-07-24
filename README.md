# bootstrap-analysis

Bootstrap analysis tools for lattice-QCD style workflows, with support for
correlated bootstrap samples, covariance matrices, least-squares fits, Gaussian
priors, serialization, plotting helpers, and diagnostics.

The package is built around data points that contain a central value and a set
of bootstrap replicas. Sample-set metadata is carried through arithmetic and
fit results so correlations between data points can be handled explicitly.

## Installation

The project requires Python 3.11 or newer and depends on NumPy and SciPy.

From a checkout of this repository:

```bash
python3 -m pip install .
```

For plotting helpers, make sure Matplotlib is installed in the environment.

## Running Tests

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -p no:cacheprovider tests
```

## Quick Example

```python
import numpy as np

from bootstrap_analysis import BootstrapData, direct_fit


def linear_ansatz(parameters, coordinates):
    return parameters[0] + parameters[1] * coordinates


rng = np.random.default_rng(1234)
data = {}
for coordinate in range(5):
    samples = 1.0 + 2.0 * coordinate + rng.normal(0.0, 0.05, size=200)
    data[coordinate] = BootstrapData.from_samples(
        samples,
        sample_set_id="ensemble-a",
        n_bootstrap_samples=500,
        rng=1234,
    )

fit_result = direct_fit(data, linear_ansatz, n_parameters=2)

print(fit_result[0])  # intercept
print(fit_result[1])  # slope
```

## Core Concepts

### BootstrapData

`BootstrapData` represents one scalar or array-valued observable:

- `mean`: central value
- `bootstrap_samples`: bootstrap replicas
- `uncertainty` and `variance`: bootstrap uncertainty estimates
- `sample_set_ids`: sample sets, such as lattice ensembles or Markov chains
- `bin_size`: binning metadata for the original samples

NumPy ufuncs and arithmetic operators propagate both the mean and bootstrap
replicas. Direct arithmetic between disjoint sample sets is rejected because
there is no common paired bootstrap sample space.

### BootstrapResampler

`BootstrapResampler` provides reusable bootstrap index sequences. Use it when
multiple data points must be resampled with identical original-sample indices to
preserve correlations:

```python
from bootstrap_analysis import BootstrapData, BootstrapResampler

resampler = BootstrapResampler(n_samples=100, n_bootstrap_samples=500, rng=1234)

first = BootstrapData.from_samples(first_samples, "ensemble-a", resampler=resampler)
second = BootstrapData.from_samples(second_samples, "ensemble-a", resampler=resampler)
```

When passing a live `np.random.Generator` directly to `from_samples`, repeated
calls advance the generator state and therefore produce different bootstrap
index sequences. Reuse `BootstrapResampler` when paired sequences are required.

### Covariance Tools

The covariance module provides:

- `covariance`
- `covariance_matrix`
- `correlation_matrix`
- Cholesky factors for covariance and correlation matrices
- inverse Cholesky whitening matrices
- symmetric matrix regularization

Covariances between disjoint sample sets are zero. Covariances between
overlapping sample sets require compatible bootstrap counts and bin sizes.

### Data Sets

`BootstrapDataSet` stores ordered scalar bootstrap data points and exposes:

- coordinates
- means
- uncertainties
- bootstrap sample matrix
- lazy covariance and correlation matrices
- fit-range selection

### Fits

The fitting layer provides single-data-set and combined-data-set least-squares
workflows:

- `fit_scan`: fit central values
- `full_fit`: fit every bootstrap replica using a scan result
- `direct_fit`: run `fit_scan` and `full_fit`
- `combined_fit_scan`
- `full_combined_fit`
- `direct_combined_fit`

Fits can be uncorrelated or correlated. Correlated fits use inverse Cholesky
covariance whitening. Fit parameters are returned as `BootstrapData`, so their
correlations with dependent data points can be propagated through later
analysis steps.

### Priors and Residuals

`GaussianPriors` adds prior residuals for selected fit parameters. Priors can be
created from means and uncertainties, a covariance matrix, or strings such as
`"1.23(4)"`.

Residual functors are available for uncorrelated, correlated, and combined
fits. `Chi2`, `SingleDataSetChi2`, and `CombinedDataSetChi2` wrap these
residuals to compute scalar chi-square values.

### Serialization

Bootstrap data points and data sets can be saved to and loaded from `.npz`
archives:

```python
from bootstrap_analysis import save_bootstrap_data, load_bootstrap_data

save_bootstrap_data("point.npz", data_point)
loaded = load_bootstrap_data("point.npz")
```

Serialization preserves bootstrap replicas, means, bin sizes, and sample-set
metadata.

### Diagnostics and Plotting

Diagnostics include covariance eigenvalues, rank, condition number, symmetry,
and positive-definiteness checks. Helper functions support bin-size scans,
fit-range scans, and fit-parameter covariance or correlation matrices.

Plotting helpers are provided for data points, covariance matrices, correlation
matrices, fitted curves, and bootstrap fit bands.

### Interoperability

`from_pyerrors` converts [pyerrors](https://fjosw.github.io/pyerrors/pyerrors.html)-style observables into `BootstrapData` by
using replica values built from `r_values` and `deltas`.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).
