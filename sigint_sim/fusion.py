"""Correlación temporal de interceptaciones, sin identidad persistente de emisor."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .config import FusionConfig
from .geolocation import solve_bearings
from .models import Intercept, RF_FIELDS, Sensor


@dataclass
class CorrelationScore:
    total: float
    components: dict[str, float]


def _numeric_score(left: float, right: float, tolerance_pct: float, scale: float) -> float:
    """Da puntuación completa dentro de tolerancia y degrada gradualmente fuera."""
    limit = max(scale * tolerance_pct / 100.0, 1e-9)
    excess = max(0.0, abs(left - right) - limit)
    return max(0.0, 100.0 * (1.0 - excess / limit))


def _effective_tolerance(config: FusionConfig, key: str) -> float:
    return (config.global_tolerance_pct if config.mode == "simple"
            else config.tolerances.get(key, config.global_tolerance_pct))


def score_pair(
    left: Intercept,
    right: Intercept,
    config: FusionConfig,
    sensors: dict[int, Sensor],
) -> CorrelationScore:
    """Compara dos observaciones; deliberadamente no consulta transmission_id."""
    frequency_scale = max(abs(float(left.rf["frequency"])), 1.0)
    power_scale = max(abs(float(left.rf["power"])), abs(float(right.rf["power"])), 1.0)
    duration_scale = max(left.duration, right.duration, 1.0)
    # La escala de tiempo usa la duración típica de una transmisión, no el epoch.
    time_scale = max(left.duration, right.duration, 6.0)
    time_delta = (abs(left.timestamp_start - right.timestamp_start)
                  + abs(left.timestamp_end - right.timestamp_end)) / 2.0
    components = {
        "frequency": _numeric_score(
            float(left.rf["frequency"]), float(right.rf["frequency"]),
            _effective_tolerance(config, "frequency"), frequency_scale,
        ),
        "power": _numeric_score(
            float(left.rf["power"]), float(right.rf["power"]),
            _effective_tolerance(config, "power"), power_scale,
        ),
        "duration": _numeric_score(
            left.duration, right.duration,
            _effective_tolerance(config, "duration"), duration_scale,
        ),
        "timestamp": _numeric_score(
            time_delta, 0.0, _effective_tolerance(config, "timestamp"), time_scale,
        ),
        "length": _numeric_score(
            float(left.rf["length"]), float(right.rf["length"]),
            _effective_tolerance(config, "length"),
            max(float(left.rf["length"]), 1.0),
        ),
        "crc_errors": _numeric_score(
            float(left.rf["crc_errors"]), float(right.rf["crc_errors"]),
            _effective_tolerance(config, "crc_errors"),
            max(float(left.rf["crc_errors"]), float(right.rf["crc_errors"]), 1.0),
        ),
    }

    # Bearings de sensores distintos no deben compararse como ángulos iguales.
    # Su evidencia es la geometría del cruce de las LOB observadas.
    geo = solve_bearings((left, right), sensors)
    bearing_tolerance = _effective_tolerance(config, "bearing")
    components["bearing"] = (
        _numeric_score(100.0 - geo.crossing_quality, 0.0, bearing_tolerance, 100.0)
        if geo else 0.0
    )

    metadata_names = [name for name in RF_FIELDS
                      if name not in {"frequency", "power", "length", "crc_errors"}]
    metadata_scores: list[float] = []
    for name in metadata_names:
        a, b = left.rf.get(name), right.rf.get(name)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            metadata_scores.append(_numeric_score(
                float(a), float(b), _effective_tolerance(config, "metadata"),
                max(abs(float(a)), abs(float(b)), 1.0),
            ))
        else:
            metadata_scores.append(100.0 if a == b else 0.0)
    components["metadata"] = sum(metadata_scores) / max(len(metadata_scores), 1)

    weights = {
        "frequency": 0.20, "power": 0.08, "duration": 0.12,
        "timestamp": 0.16, "bearing": 0.12, "length": 0.05,
        "crc_errors": 0.05, "metadata": 0.22,
    }
    total = sum(components[key] * weight for key, weight in weights.items())
    return CorrelationScore(total, components)


def score_candidate(
    candidate: Intercept,
    members: Iterable[Intercept],
    config: FusionConfig,
    sensors: dict[int, Sensor],
) -> CorrelationScore:
    """Promedia correlaciones con los miembros de una emisión todavía activa."""
    comparisons = [score_pair(candidate, member, config, sensors) for member in members]
    if not comparisons:
        return CorrelationScore(0.0, {})
    keys = comparisons[0].components
    components = {
        key: sum(score.components[key] for score in comparisons) / len(comparisons)
        for key in keys
    }
    weights = {
        "frequency": 0.20, "power": 0.08, "duration": 0.12,
        "timestamp": 0.16, "bearing": 0.12, "length": 0.05,
        "crc_errors": 0.05, "metadata": 0.22,
    }
    return CorrelationScore(sum(components[key] * weight for key, weight in weights.items()),
                            components)
