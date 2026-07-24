import sys
import os

sys.path.append(f"{os.path.dirname(os.path.realpath(__file__))}/../")

import numpy

from bootstrap_analysis import (
    BootstrapData,
    full_fit,
    fit_scan,
    FitScanResult,
    FitResult,
    full_combined_fit,
    combined_fit_scan,
    CombinedFitScanResult,
    CombinedFitResult,
)


class CornellParameters:
    alpha = 0.3
    sigma = 5.42
    lambda_ls = 1.0


def cornell_ansatz(parameters, r: float) -> float:
    return -parameters[0] / r + parameters[1] * r


def spin_orbit_ansatz(parameters, r: float) -> float:
    return parameters[0] / r**2 + parameters[2] / r


N_SAMPLES = 1000
DISTANCES = numpy.arange(1, 16) * 0.1
CORNELL_VALUES = cornell_ansatz(
    [CornellParameters.alpha, CornellParameters.sigma], DISTANCES
)
SPIN_ORBIT_VALUES = spin_orbit_ansatz(
    [CornellParameters.alpha, None, CornellParameters.lambda_ls], DISTANCES
)
CORNELL_SIGMAS = (
    numpy.sqrt(N_SAMPLES)
    * 0.05
    * numpy.exp(
        -numpy.log(10) * (DISTANCES[-1] - DISTANCES) / (DISTANCES[-1] - DISTANCES[0])
    )
)
SPIN_ORBIT_SIGMAS = (
    numpy.sqrt(N_SAMPLES)
    * 0.5
    * numpy.exp(
        -numpy.log(10) * (DISTANCES[-1] - DISTANCES) / (DISTANCES[-1] - DISTANCES[0])
    )
)
SAMPLES_CORNELL_A = CORNELL_VALUES + numpy.random.Generator(
    numpy.random.MT19937(1234)
).normal(loc=0.0, scale=CORNELL_SIGMAS, size=(N_SAMPLES, DISTANCES.shape[0]))
BOOTSTRAP_SAMPLES_CORNELL_A = {
    distance: BootstrapData.from_samples(samples, "A")
    for distance, samples in zip(DISTANCES, SAMPLES_CORNELL_A.T)
}
SAMPLES_CORNELL_B = CORNELL_VALUES + numpy.random.Generator(
    numpy.random.MT19937(5678)
).normal(loc=0.0, scale=CORNELL_SIGMAS, size=(N_SAMPLES, DISTANCES.shape[0]))
BOOTSTRAP_SAMPLES_CORNELL_B = {
    distance: BootstrapData.from_samples(samples, "B")
    for distance, samples in zip(DISTANCES, SAMPLES_CORNELL_B.T)
}
SAMPLES_SPIN_ORBIT = SPIN_ORBIT_VALUES + numpy.random.Generator(
    numpy.random.MT19937(987)
).normal(loc=0.0, scale=SPIN_ORBIT_SIGMAS, size=(N_SAMPLES, DISTANCES.shape[0]))
BOOTSTRAP_SAMPLES_SPIN_ORBIT = {
    distance: BootstrapData.from_samples(samples, "A")
    for distance, samples in zip(DISTANCES, SAMPLES_SPIN_ORBIT.T)
}


def print_data() -> None:
    print(DISTANCES)
    print(CORNELL_VALUES)
    print(SPIN_ORBIT_VALUES)
    print(CORNELL_SIGMAS / numpy.sqrt(N_SAMPLES))
    print(SAMPLES_CORNELL_A.shape)
    print(SAMPLES_CORNELL_A.mean(axis=0))
    print(SAMPLES_CORNELL_A.std(axis=0) / numpy.sqrt(N_SAMPLES))
    print(BOOTSTRAP_SAMPLES_CORNELL_A)


def main() -> None:
    fit_scan_result = fit_scan(
        BOOTSTRAP_SAMPLES_CORNELL_A,
        cornell_ansatz,
        initial_guess=[CornellParameters.alpha, CornellParameters.sigma],
    )
    print(fit_scan_result)
    fit_result = full_fit(BOOTSTRAP_SAMPLES_CORNELL_A, fit_scan_result)
    print(fit_result)
    combined_fit_scal_result = combined_fit_scan(
        {
            "A": BOOTSTRAP_SAMPLES_CORNELL_A,
            "B": BOOTSTRAP_SAMPLES_CORNELL_B,
        },
        {
            "A": cornell_ansatz,
            "B": cornell_ansatz,
        }
    )
    combined_fit_result = full_combined_fit(
        {
            "A": BOOTSTRAP_SAMPLES_CORNELL_A,
            "B": BOOTSTRAP_SAMPLES_CORNELL_B,
        },
        combined_fit_scal_result,
    )
    print(combined_fit_result)
    combined_fit_scal_result = combined_fit_scan(
        {
            "A": BOOTSTRAP_SAMPLES_CORNELL_A,
            "B": BOOTSTRAP_SAMPLES_SPIN_ORBIT,
        },
        {
            "A": cornell_ansatz,
            "B": spin_orbit_ansatz,
        }
    )
    combined_fit_result = full_combined_fit(
        {
            "A": BOOTSTRAP_SAMPLES_CORNELL_A,
            "B": BOOTSTRAP_SAMPLES_SPIN_ORBIT,
        },
        combined_fit_scal_result,
    )
    print(combined_fit_result)


if __name__ == "__main__":
    main()
