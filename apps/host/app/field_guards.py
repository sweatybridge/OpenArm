"""Strict, bool-rejecting numeric and scalar guards for boundary validation.

Python's ``bool`` is a subclass of ``int``, so ``isinstance(True, (int, float))``
is ``True`` and ``int(True) == 1``. Similarly, ``float(10**400)`` raises
``OverflowError`` rather than ``ValueError``, and ``NaN``/``Inf`` pass ordinary
type checks while silently inverting comparisons.

Every trust boundary (HTTP inputs, VLM payloads, telemetry samples, oracle
thresholds, media dimensions, MCAP metadata) should validate numbers through
these helpers so invalid values fail closed at the boundary.
"""
from __future__ import annotations

import math
from typing import Any


def is_finite_number(value: Any) -> bool:
    """Return True iff ``value`` is an ``int`` or ``float`` (not ``bool``) and finite."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(float(value))
    except OverflowError:
        return False


def require_bool(value: Any, field: str) -> bool:
    """Validate that ``value`` is strictly a ``bool``."""
    if not isinstance(value, bool):
        raise ValueError(f"{field} must be a bool, got {type(value).__name__}")
    return value


def require_non_empty_str(value: Any, field: str) -> str:
    """Validate that ``value`` is a non-empty, non-whitespace ``str``."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value


def require_int(value: Any, field: str) -> int:
    """Validate that ``value`` is strictly an ``int`` (rejecting ``bool``)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an int, got {type(value).__name__}")
    return value


def require_int_in_range(
    value: Any,
    field: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    """Validate that ``value`` is a strict ``int`` within optional inclusive bounds."""
    num = require_int(value, field)
    if minimum is not None and num < minimum:
        raise ValueError(f"{field} must be >= {minimum}, got {num}")
    if maximum is not None and num > maximum:
        raise ValueError(f"{field} must be <= {maximum}, got {num}")
    return num


def require_finite_float(value: Any, field: str) -> float:
    """Validate that ``value`` is a finite ``int`` or ``float`` (rejecting ``bool``)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite number, got {type(value).__name__}")
    try:
        num = float(value)
    except OverflowError as exc:
        raise ValueError(f"{field} overflows float range") from exc
    if not math.isfinite(num):
        raise ValueError(f"{field} must be finite, got {value!r}")
    return num


def require_positive_float(value: Any, field: str) -> float:
    """Validate that ``value`` is a strictly positive finite float."""
    num = require_finite_float(value, field)
    if num <= 0.0:
        raise ValueError(f"{field} must be > 0, got {num}")
    return num


def require_non_negative_float(value: Any, field: str) -> float:
    """Validate that ``value`` is a finite float >= 0."""
    num = require_finite_float(value, field)
    if num < 0.0:
        raise ValueError(f"{field} must be >= 0, got {num}")
    return num
