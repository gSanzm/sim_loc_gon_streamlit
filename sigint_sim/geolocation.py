"""Cruce de líneas de bearing en coordenadas cartesianas locales."""

from __future__ import annotations

import math
from collections.abc import Sequence

from .models import GeoSolution, Intercept, Sensor


def ray_endpoint(sensor: Sensor, bearing: float, world_size: float) -> tuple[float, float]:
    """Proyecta un bearing hasta el borde del plano cartesiano."""
    angle = math.radians(bearing)
    dx, dy = math.sin(angle), -math.cos(angle)
    distances = [float("inf")]
    if dx > 0:
        distances.append((world_size - sensor.x) / dx)
    elif dx < 0:
        distances.append((0.0 - sensor.x) / dx)
    if dy > 0:
        distances.append((world_size - sensor.y) / dy)
    elif dy < 0:
        distances.append((0.0 - sensor.y) / dy)
    distance = min(value for value in distances if value >= 0)
    return sensor.x + dx * distance, sensor.y + dy * distance


def solve_bearings(
    intercepts: Sequence[Intercept],
    sensor_positions: dict[int, Sensor],
) -> GeoSolution | None:
    """Calcula el punto de mínimos cuadrados de varias LOB ruidosas.

    Cada bearing se convierte en una recta infinita. Se minimiza la distancia
    perpendicular del punto a todas las rectas; no se usan posiciones de
    emisores ni líneas dibujadas por la interfaz como entrada del cálculo.
    """
    usable: list[tuple[float, float, float, float]] = []
    for intercept in intercepts:
        sensor = sensor_positions.get(intercept.sensor_id)
        if sensor is None:
            continue
        angle = math.radians(intercept.bearing)
        dx, dy = math.sin(angle), -math.cos(angle)
        usable.append((sensor.x, sensor.y, dx, dy))
    if len(usable) < 2:
        return None

    # La matriz suma las proyecciones normales (I - d*d^T) de cada recta.
    a11 = a22 = b1 = b2 = a12 = 0.0
    for px, py, dx, dy in usable:
        n11, n12, n22 = 1.0 - dx * dx, -dx * dy, 1.0 - dy * dy
        a11 += n11
        a12 += n12
        a22 += n22
        b1 += n11 * px + n12 * py
        b2 += n12 * px + n22 * py

    determinant = a11 * a22 - a12 * a12
    if determinant < 1e-8:
        return None
    x = (b1 * a22 - b2 * a12) / determinant
    y = (a11 * b2 - a12 * b1) / determinant

    residuals: list[float] = []
    for px, py, dx, dy in usable:
        vx, vy = x - px, y - py
        measured = math.degrees(math.atan2(dy, dx))
        observed = math.degrees(math.atan2(vy, vx))
        difference = abs((observed - measured + 180.0) % 360.0 - 180.0)
        # Una LOB es una recta: un sentido opuesto describe la misma línea.
        difference = min(difference, abs(180.0 - difference))
        residuals.append(difference)
    rms = math.sqrt(sum(value * value for value in residuals) / len(residuals))

    crossing_angles: list[float] = []
    for index, (_, _, dx1, dy1) in enumerate(usable):
        for _, _, dx2, dy2 in usable[index + 1:]:
            dot = min(1.0, max(-1.0, abs(dx1 * dx2 + dy1 * dy2)))
            crossing_angles.append(math.degrees(math.acos(dot)))
    # Penaliza geometrías casi paralelas y cruces incompatibles con los datos.
    crossing_quality = (sum(math.sin(math.radians(a)) for a in crossing_angles)
                        / len(crossing_angles)) * 100.0
    crossing_quality *= max(0.0, 1.0 - rms / 30.0)
    return GeoSolution(x, y, rms, crossing_quality)
