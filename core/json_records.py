"""Decode JSON records without silently choosing between repeated fields."""

from __future__ import annotations

import json
from typing import Any


def _unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Reject JSON objects where the last value would silently hide an earlier one."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate field {key!r}")
        result[key] = value
    return result


def loads_unique(data: str | bytes) -> Any:
    """Require unique field names at every level, including inside arrays."""
    return json.loads(data, object_pairs_hook=_unique_fields)
