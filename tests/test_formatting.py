import pytest

from bootstrap_analysis import (
    format_value_with_uncertainty,
    parse_value_with_uncertainty,
)


def test_parse_value_with_uncertainty() -> None:
    assert parse_value_with_uncertainty("1.234(5)") == (1.234, 0.005)
    assert parse_value_with_uncertainty("-1.234(56)") == (-1.234, 0.056)
    assert parse_value_with_uncertainty("12(3)") == (12.0, 3.0)


def test_parse_rejects_invalid_format() -> None:
    with pytest.raises(ValueError):
        parse_value_with_uncertainty("1.234 +/- 0.005")


def test_format_value_with_explicit_significant_digits() -> None:
    assert format_value_with_uncertainty(
        1.2342,
        0.0051,
        significant_digits=1,
    ) == "1.234(5)"


def test_format_value_with_conventional_significant_digits() -> None:
    assert format_value_with_uncertainty(1.2342, 0.00123) == "1.2342(12)"
    assert format_value_with_uncertainty(1.2342, 0.00456) == "1.234(5)"
