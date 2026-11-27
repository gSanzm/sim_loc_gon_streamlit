"""Configuración validada y persistida del escenario de simulación."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from typing import Any


@dataclass
class SensorConfig:
    """Configuración de un sensor y su posición en el plano ficticio."""

    x: float
    y: float
    angular_error_deg: float = 2.0


@dataclass
class EmitterConfig:
    """Parámetros de movimiento y actividad de un emisor simulado."""

    speed: float = 12.0
    transmit_probability: float = 0.35


@dataclass
class FusionConfig:
    """Tolerancias del correlador; las tolerancias numéricas son porcentajes."""

    mode: str = "simple"
    global_tolerance_pct: float = 5.0
    threshold: float = 78.0
    tolerances: dict[str, float] = field(default_factory=lambda: {
        "frequency": 0.5,
        "power": 12.0,
        "duration": 30.0,
        "timestamp": 2.0,
        "bearing": 65.0,
        "length": 15.0,
        "crc_errors": 100.0,
        "metadata": 15.0,
    })


@dataclass
class AppConfig:
    """Opciones para iniciar y reconfigurar una simulación completa."""

    sensors: list[SensorConfig] = field(default_factory=lambda: [
        SensorConfig(120.0, 160.0, 2.0),
        SensorConfig(850.0, 180.0, 2.0),
        SensorConfig(490.0, 870.0, 2.0),
    ])
    emitters: list[EmitterConfig] = field(default_factory=lambda: [
        EmitterConfig(12.0, 0.35),
        EmitterConfig(7.0, 0.25),
    ])
    metadata_noise_pct: float = 2.0
    fusion: FusionConfig = field(default_factory=FusionConfig)

    def validate(self) -> None:
        """Rechaza valores inválidos antes de tocar el escenario activo."""
        if len(self.sensors) < 2:
            raise ValueError("Se requieren al menos dos sensores.")
        if not self.emitters:
            raise ValueError("Se requiere al menos un emisor.")
        for index, sensor in enumerate(self.sensors, start=1):
            if not (0 <= sensor.x <= 1000 and 0 <= sensor.y <= 1000):
                raise ValueError(f"La posición del sensor {index} debe estar entre 0 y 1000.")
            if not (0 < sensor.angular_error_deg <= 45):
                raise ValueError(f"El error angular del sensor {index} debe estar entre 0 y 45 grados.")
        for index, emitter in enumerate(self.emitters, start=1):
            if not (0 <= emitter.speed <= 300):
                raise ValueError(f"La velocidad del emisor {index} debe estar entre 0 y 300.")
            if not (0 <= emitter.transmit_probability <= 1):
                raise ValueError(f"La probabilidad del emisor {index} debe estar entre 0 y 1.")
        if not (0 <= self.metadata_noise_pct <= 50):
            raise ValueError("El ruido de metadatos debe estar entre 0 y 50 por ciento.")
        if self.fusion.mode not in ("simple", "advanced"):
            raise ValueError("El modo de fusión debe ser simple o advanced.")
        if not (0 <= self.fusion.global_tolerance_pct <= 100):
            raise ValueError("La tolerancia global debe estar entre 0 y 100 por ciento.")
        if not (0 <= self.fusion.threshold <= 100):
            raise ValueError("El umbral de fusión debe estar entre 0 y 100.")
        for name, value in self.fusion.tolerances.items():
            if not (0 <= value <= 100):
                raise ValueError(f"La tolerancia de {name} debe estar entre 0 y 100 por ciento.")

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, payload: str) -> "AppConfig":
        """Carga configuración de SQLite manteniendo compatibilidad con valores omitidos."""
        raw: dict[str, Any] = json.loads(payload)
        config = cls(
            sensors=[SensorConfig(**item) for item in raw.get("sensors", [])],
            emitters=[EmitterConfig(**item) for item in raw.get("emitters", [])],
            metadata_noise_pct=raw.get("metadata_noise_pct", 2.0),
            fusion=FusionConfig(**raw.get("fusion", {})),
        )
        config.validate()
        return config
