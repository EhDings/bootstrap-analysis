"""Formatting helpers for values with statistical uncertainties."""

from __future__ import annotations

import math
import re


_VALUE_WITH_UNCERTAINTY = re.compile(
    r"^\s*(?P<value>[+-]?(?:\d+(?:\.\d*)?|\.\d+))"
    r"\((?P<uncertainty>\d+)\)\s*$"
)


def parse_value_with_uncertainty(text: str) -> tuple[float, float]:
    """Parse strings such as ``1.234(5)`` into value and uncertainty."""
    match = _VALUE_WITH_UNCERTAINTY.match(text)
    if match is None:
        raise ValueError(f"Cannot parse value-with-uncertainty string: {text!r}.")

    value_text = match.group("value")
    uncertainty_digits = match.group("uncertainty")
    decimal_places = _count_decimal_places(value_text)
    uncertainty = int(uncertainty_digits) * 10.0 ** (-decimal_places)
    return float(value_text), uncertainty


def format_value_with_uncertainty(
    value: float,
    uncertainty: float,
    *,
    significant_digits: int | None = None,
) -> str:
    """Format a central value and uncertainty as ``1.234(5)``."""
    value = float(value)
    uncertainty = float(uncertainty)
    _validate_finite_number(value, "value")
    _validate_finite_number(uncertainty, "uncertainty")

    if uncertainty < 0.0:
        raise ValueError("uncertainty must be non-negative.")
    if uncertainty == 0.0:
        return f"{value}(0)"

    if significant_digits is None:
        significant_digits = _conventional_significant_digits(uncertainty)
    if not isinstance(significant_digits, int):
        raise TypeError("significant_digits must be an integer or None.")
    if significant_digits < 1:
        raise ValueError("significant_digits must be positive.")

    exponent = math.floor(math.log10(uncertainty))
    decimal_places = max(0, -exponent + significant_digits - 1)
    rounded_uncertainty = round(uncertainty, decimal_places)

    if rounded_uncertainty >= 10.0 ** (exponent + 1):
        exponent = math.floor(math.log10(rounded_uncertainty))
        decimal_places = max(0, -exponent + significant_digits - 1)
        rounded_uncertainty = round(uncertainty, decimal_places)

    rounded_value = round(value, decimal_places)
    uncertainty_digits = int(round(rounded_uncertainty * 10**decimal_places))
    return f"{rounded_value:.{decimal_places}f}({uncertainty_digits})"


def _count_decimal_places(value_text: str) -> int:
    if "." not in value_text:
        return 0
    return len(value_text.partition(".")[2])


def _conventional_significant_digits(uncertainty: float) -> int:
    exponent = math.floor(math.log10(uncertainty))
    first_three_digits = int(uncertainty / 10.0 ** (exponent - 2))
    return 2 if first_three_digits <= 354 else 1


def _validate_finite_number(value: float, name: str) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")
