"""Self-describing indicator registry & metadata (inspired by talib.abstract)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(frozen=True, slots=True)
class IndicatorSpec:
    """Metadata describing an indicator's inputs, parameters, outputs, and group."""

    name: str
    group: str
    fn: Callable[..., Any]
    input_names: tuple[str, ...]
    parameters: dict[str, Any] = field(default_factory=dict)
    output_names: tuple[str, ...] = ("real",)
    overlay: bool = False

    def lookback(self, **params: Any) -> int:
        merged = {**self.parameters, **params}
        if "timeperiod" in merged:
            return int(merged["timeperiod"]) - 1
        if "slowperiod" in merged and "signalperiod" in merged:
            return int(merged["slowperiod"]) + int(merged["signalperiod"]) - 2
        return 0


INDICATOR_REGISTRY: dict[str, IndicatorSpec] = {}


def register_indicator(spec: IndicatorSpec) -> IndicatorSpec:
    INDICATOR_REGISTRY[spec.name] = spec
    return spec


def get_functions() -> list[str]:
    return sorted(INDICATOR_REGISTRY.keys())


def get_function_groups() -> dict[str, list[str]]:
    groups: dict[str, list[str]] = {}
    for name, spec in INDICATOR_REGISTRY.items():
        groups.setdefault(spec.group, []).append(name)
    for vals in groups.values():
        vals.sort()
    return groups
