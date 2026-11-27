"""Modelos de dominio compartidos por simulación, fusión y almacenamiento."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import random


# Estos son los campos RF deliberadamente conservados del formato inspirado en DMR.
RF_FIELDS = (
    "label", "frequency", "power", "slot", "source", "destination", "model",
    "network", "site", "registration", "source_type", "color_code", "broadcast",
    "emergency", "priority", "encryption", "privacy_key", "privacy_key_id",
    "fid", "flco", "status", "length", "crc_errors",
)

@dataclass
class RFMetadata:
    """Metadatos de una emisión; son constantes para el emisor durante el escenario."""

    label: str
    frequency: float
    power: float
    slot: int
    source: str
    destination: str
    model: str
    network: str
    site: str
    registration: str
    source_type: str
    color_code: int
    broadcast: bool
    emergency: bool
    priority: int
    encryption: bool
    privacy_key: str
    privacy_key_id: int
    fid: int
    flco: str
    status: str
    length: int
    crc_errors: int

    def as_dict(self) -> dict[str, object]:
        return {name: getattr(self, name) for name in RF_FIELDS}

    @classmethod
    def random_profile(cls, emitter_number: int) -> "RFMetadata":
        """Genera una identidad RF ficticia, sin asociarla a equipos reales."""
        rng = random
        return cls(
            label=f"DMR-{emitter_number:02d}",
            frequency=round(rng.uniform(136.0, 174.0), 5),
            power=round(rng.uniform(-105.0, -55.0), 2),
            slot=rng.randint(1, 2),
            source=f"{rng.randint(100000, 999999)}",
            destination=f"{rng.randint(100000, 999999)}",
            model=rng.choice(("Portable-X", "Mobile-Y", "Repeater-Z")),
            network=f"NET-{rng.randint(1, 8):02d}",
            site=f"SITE-{rng.randint(1, 20):02d}",
            registration=rng.choice(("Registered", "Roaming", "Unknown")),
            source_type=rng.choice(("Radio", "Console", "Gateway")),
            color_code=rng.randint(0, 15),
            broadcast=rng.random() < 0.08,
            emergency=rng.random() < 0.03,
            priority=rng.randint(1, 4),
            encryption=rng.random() < 0.2,
            privacy_key=f"KEY-{rng.randint(1, 12):02d}",
            privacy_key_id=rng.randint(0, 255),
            fid=rng.randint(0, 255),
            flco=rng.choice(("Group Voice", "Private Voice", "Data")),
            status=rng.choice(("Normal", "Active", "Idle")),
            length=rng.randint(8, 320),
            crc_errors=rng.randint(0, 2),
        )


@dataclass
class Sensor:
    id: int
    name: str
    x: float
    y: float
    angular_error_deg: float


@dataclass
class Emitter:
    id: int
    name: str
    x: float
    y: float
    heading_rad: float
    speed: float
    transmit_probability: float
    metadata: RFMetadata
    transmission_id: int | None = None
    transmission_end: float = 0.0

    @property
    def transmitting(self) -> bool:
        return self.transmission_id is not None

    def move(self, dt: float, world_size: float = 1000.0) -> None:
        """Avanza a velocidad constante y refleja la trayectoria en los bordes."""
        distance = self.speed * dt
        self.x += math.cos(self.heading_rad) * distance
        self.y += math.sin(self.heading_rad) * distance
        if self.x < 10 or self.x > world_size - 10:
            self.heading_rad = math.pi - self.heading_rad
            self.x = min(max(self.x, 10), world_size - 10)
        if self.y < 10 or self.y > world_size - 10:
            self.heading_rad = -self.heading_rad
            self.y = min(max(self.y, 10), world_size - 10)


@dataclass
class Intercept:
    id: int
    sensor_id: int
    transmission_id: int
    timestamp_start: float
    timestamp_end: float
    bearing: float
    duration: float
    rf: dict[str, object] = field(default_factory=dict)


@dataclass
class FusedEmission:
    id: int
    started_at: float
    ended_at: float | None = None
    status: str = "active"


@dataclass
class GeoSolution:
    x: float
    y: float
    rms_residual_deg: float
    crossing_quality: float
