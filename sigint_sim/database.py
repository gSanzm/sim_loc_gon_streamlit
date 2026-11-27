"""Capa SQLite normalizada para entidades, interceptaciones y soluciones históricas."""

from __future__ import annotations

from dataclasses import fields
from functools import wraps
from pathlib import Path
import random
import sqlite3
from threading import RLock
import time
from typing import Any, Callable, TypeVar

from .config import AppConfig
from .models import (
    Emitter, Intercept, RFMetadata, RF_FIELDS, Sensor,
)


_RF_TYPES = {
    "label": "TEXT", "frequency": "REAL", "power": "REAL", "slot": "INTEGER",
    "source": "TEXT", "destination": "TEXT", "model": "TEXT", "network": "TEXT",
    "site": "TEXT", "registration": "TEXT", "source_type": "TEXT",
    "color_code": "INTEGER", "broadcast": "INTEGER", "emergency": "INTEGER",
    "priority": "INTEGER", "encryption": "INTEGER", "privacy_key": "TEXT",
    "privacy_key_id": "INTEGER", "fid": "INTEGER", "flco": "TEXT",
    "status": "TEXT", "length": "INTEGER", "crc_errors": "INTEGER",
}

_T = TypeVar("_T")


def _synchronized(method: Callable[..., _T]) -> Callable[..., _T]:
    @wraps(method)
    def wrapper(self: Database, *args: Any, **kwargs: Any) -> _T:
        with self._lock:
            return method(self, *args, **kwargs)

    return wrapper


class Database:
    """Acceso sincronizado a SQLite para una sesión de la aplicación."""

    def __init__(self, path: str | Path = "sigint_sim.sqlite3") -> None:
        self._lock = RLock()
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path, check_same_thread=False)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys = ON")
        self._create_schema()

    @_synchronized
    def _create_schema(self) -> None:
        rf_columns = ", ".join(f"{name} {_RF_TYPES[name]}" for name in RF_FIELDS)
        transmission_rf_columns = rf_columns.replace("status TEXT", "rf_status TEXT")
        self.connection.executescript(f"""
            CREATE TABLE IF NOT EXISTS sensors (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL UNIQUE,
                x REAL NOT NULL, y REAL NOT NULL,
                angular_error_deg REAL NOT NULL,
                active INTEGER NOT NULL DEFAULT 1
            );
            CREATE TABLE IF NOT EXISTS emitters (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL UNIQUE,
                x REAL NOT NULL, y REAL NOT NULL, heading_rad REAL NOT NULL,
                speed REAL NOT NULL, transmit_probability REAL NOT NULL,
                active INTEGER NOT NULL DEFAULT 1,
                {rf_columns}
            );
            CREATE TABLE IF NOT EXISTS transmissions (
                id INTEGER PRIMARY KEY,
                emitter_id INTEGER NOT NULL REFERENCES emitters(id),
                timestamp_start REAL NOT NULL,
                timestamp_end REAL,
                duration REAL NOT NULL,
                status TEXT NOT NULL,
                {transmission_rf_columns}
            );
            CREATE TABLE IF NOT EXISTS intercepts (
                id INTEGER PRIMARY KEY,
                sensor_id INTEGER NOT NULL REFERENCES sensors(id),
                transmission_id INTEGER NOT NULL REFERENCES transmissions(id),
                timestamp_start REAL NOT NULL,
                timestamp_end REAL NOT NULL,
                bearing REAL NOT NULL,
                duration REAL NOT NULL,
                {rf_columns}
            );
            CREATE TABLE IF NOT EXISTS fused_emissions (
                id INTEGER PRIMARY KEY,
                timestamp_start REAL NOT NULL,
                timestamp_end REAL,
                status TEXT NOT NULL,
                fusion_score REAL NOT NULL,
                intercept_count INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS fused_intercept_members (
                fused_emission_id INTEGER NOT NULL REFERENCES fused_emissions(id),
                intercept_id INTEGER NOT NULL UNIQUE REFERENCES intercepts(id),
                correlation_score REAL NOT NULL,
                PRIMARY KEY (fused_emission_id, intercept_id)
            );
            CREATE TABLE IF NOT EXISTS geolocation_solutions (
                id INTEGER PRIMARY KEY,
                fused_emission_id INTEGER NOT NULL REFERENCES fused_emissions(id),
                timestamp REAL NOT NULL,
                x REAL NOT NULL, y REAL NOT NULL,
                rms_residual_deg REAL NOT NULL,
                crossing_quality REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS app_settings (
                name TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_intercepts_transmission
                ON intercepts(transmission_id);
            CREATE INDEX IF NOT EXISTS idx_fused_status
                ON fused_emissions(status, timestamp_start);
            CREATE INDEX IF NOT EXISTS idx_geo_timestamp
                ON geolocation_solutions(timestamp);
        """)
        self.connection.commit()

    @_synchronized
    def load_config(self) -> AppConfig | None:
        row = self.connection.execute(
            "SELECT value FROM app_settings WHERE name = 'config'"
        ).fetchone()
        return AppConfig.from_json(row["value"]) if row else None

    @_synchronized
    def save_config(self, config: AppConfig) -> None:
        self.connection.execute(
            "INSERT INTO app_settings(name, value) VALUES('config', ?) "
            "ON CONFLICT(name) DO UPDATE SET value = excluded.value",
            (config.to_json(),),
        )
        self.connection.commit()

    @_synchronized
    def recover_interrupted_run(self, now: float | None = None) -> None:
        """Cierra como interrumpidos los intervalos activos de una ejecución anterior."""
        now = time.time() if now is None else now
        self.connection.execute(
            "UPDATE fused_emissions SET status = 'interrupted', timestamp_end = ? "
            "WHERE status = 'active'", (now,),
        )
        self.connection.execute(
            "UPDATE transmissions SET status = 'interrupted', timestamp_end = ? "
            "WHERE status = 'active'", (now,),
        )
        self.connection.commit()

    @_synchronized
    def sync_entities(self, config: AppConfig) -> tuple[list[Sensor], list[Emitter]]:
        """Actualiza el escenario manteniendo claves e historiales existentes."""
        sensors: list[Sensor] = []
        for index, item in enumerate(config.sensors, start=1):
            name = f"Sensor {index}"
            self.connection.execute(
                "INSERT INTO sensors(name, x, y, angular_error_deg, active) "
                "VALUES(?, ?, ?, ?, 1) ON CONFLICT(name) DO UPDATE SET "
                "x=excluded.x, y=excluded.y, angular_error_deg=excluded.angular_error_deg, active=1",
                (name, item.x, item.y, item.angular_error_deg),
            )
            row = self.connection.execute("SELECT id FROM sensors WHERE name=?", (name,)).fetchone()
            sensors.append(Sensor(row["id"], name, item.x, item.y, item.angular_error_deg))
        self.connection.execute("UPDATE sensors SET active=0 WHERE name NOT IN ({})".format(
            ",".join("?" for _ in sensors)), tuple(sensor.name for sensor in sensors))

        emitters: list[Emitter] = []
        rf_names = ", ".join(RF_FIELDS)
        for index, item in enumerate(config.emitters, start=1):
            name = f"Emisor {index}"
            row = self.connection.execute(
                f"SELECT id, {rf_names} FROM emitters WHERE name=?", (name,)
            ).fetchone()
            if row:
                metadata = self._metadata_from_row(row)
                emitter_id = row["id"]
                x, y = random.uniform(80, 920), random.uniform(80, 920)
                heading = random.uniform(0, 6.283185307179586)
                self.connection.execute(
                    "UPDATE emitters SET x=?, y=?, heading_rad=?, speed=?, "
                    "transmit_probability=?, active=1 WHERE id=?",
                    (x, y, heading, item.speed, item.transmit_probability, emitter_id),
                )
            else:
                metadata = RFMetadata.random_profile(index)
                x, y = random.uniform(80, 920), random.uniform(80, 920)
                heading = random.uniform(0, 6.283185307179586)
                values = metadata.as_dict()
                columns = "name, x, y, heading_rad, speed, transmit_probability, active, " + rf_names
                placeholders = ", ".join("?" for _ in range(7 + len(RF_FIELDS)))
                cursor = self.connection.execute(
                    f"INSERT INTO emitters({columns}) VALUES({placeholders})",
                    (name, x, y, heading, item.speed, item.transmit_probability, 1,
                     *(values[key] for key in RF_FIELDS)),
                )
                emitter_id = cursor.lastrowid
            emitters.append(Emitter(
                emitter_id, name, x, y, heading, item.speed,
                item.transmit_probability, metadata,
            ))
        active_names = [emitter.name for emitter in emitters]
        self.connection.execute(
            "UPDATE emitters SET active=0 WHERE name NOT IN ({})".format(
                ",".join("?" for _ in active_names)), tuple(active_names),
        )
        self.connection.commit()
        return sensors, emitters

    @staticmethod
    def _metadata_from_row(row: sqlite3.Row) -> RFMetadata:
        values: dict[str, Any] = {field.name: row[field.name] for field in fields(RFMetadata)}
        for name in ("broadcast", "emergency", "encryption"):
            values[name] = bool(values[name])
        return RFMetadata(**values)

    @_synchronized
    def update_emitter_positions(self, emitters: list[Emitter]) -> None:
        self.connection.executemany(
            "UPDATE emitters SET x=?, y=?, heading_rad=? WHERE id=?",
            [(e.x, e.y, e.heading_rad, e.id) for e in emitters],
        )
        self.connection.commit()

    @_synchronized
    def start_transmission(self, emitter: Emitter, now: float, duration: float) -> int:
        values = emitter.metadata.as_dict()
        columns = ", ".join("rf_status" if name == "status" else name for name in RF_FIELDS)
        placeholders = ", ".join("?" for _ in RF_FIELDS)
        cursor = self.connection.execute(
            f"INSERT INTO transmissions(emitter_id, timestamp_start, timestamp_end, "
            f"duration, status, {columns}) VALUES(?, ?, NULL, ?, 'active', {placeholders})",
            (emitter.id, now, duration, *(values[name] for name in RF_FIELDS)),
        )
        self.connection.commit()
        return int(cursor.lastrowid)

    @_synchronized
    def end_transmission(self, transmission_id: int, now: float) -> None:
        self.connection.execute(
            "UPDATE transmissions SET timestamp_end=?, status='ended' WHERE id=?",
            (now, transmission_id),
        )
        self.connection.commit()

    @_synchronized
    def insert_intercept(self, intercept: Intercept) -> int:
        columns = ", ".join(RF_FIELDS)
        placeholders = ", ".join("?" for _ in RF_FIELDS)
        cursor = self.connection.execute(
            f"INSERT INTO intercepts(sensor_id, transmission_id, timestamp_start, "
            f"timestamp_end, bearing, duration, {columns}) "
            f"VALUES(?, ?, ?, ?, ?, ?, {placeholders})",
            (intercept.sensor_id, intercept.transmission_id, intercept.timestamp_start,
             intercept.timestamp_end, intercept.bearing, intercept.duration,
             *(intercept.rf[name] for name in RF_FIELDS)),
        )
        self.connection.commit()
        return int(cursor.lastrowid)

    @_synchronized
    def create_fused_emission(self, timestamp: float, score: float = 100.0) -> int:
        cursor = self.connection.execute(
            "INSERT INTO fused_emissions(timestamp_start, status, fusion_score, intercept_count) "
            "VALUES(?, 'active', ?, 0)", (timestamp, score),
        )
        self.connection.commit()
        return int(cursor.lastrowid)

    @_synchronized
    def add_fused_member(self, fused_id: int, intercept_id: int, score: float) -> None:
        self.connection.execute(
            "INSERT INTO fused_intercept_members(fused_emission_id, intercept_id, correlation_score) "
            "VALUES(?, ?, ?)", (fused_id, intercept_id, score),
        )
        self.connection.execute(
            "UPDATE fused_emissions SET intercept_count=("
            "SELECT COUNT(*) FROM fused_intercept_members WHERE fused_emission_id=?), "
            "fusion_score=CASE WHEN (SELECT COUNT(*) FROM fused_intercept_members "
            "WHERE fused_emission_id=?) > 1 THEN "
            "(SELECT AVG(correlation_score) FROM fused_intercept_members "
            "WHERE fused_emission_id=? AND intercept_id != "
            "(SELECT MIN(intercept_id) FROM fused_intercept_members "
            "WHERE fused_emission_id=?)) ELSE 100.0 END WHERE id=?",
            (fused_id, fused_id, fused_id, fused_id, fused_id),
        )
        self.connection.commit()

    @_synchronized
    def end_fused_emission(self, fused_id: int, now: float) -> None:
        self.connection.execute(
            "UPDATE fused_emissions SET status='ended', timestamp_end=? WHERE id=?",
            (now, fused_id),
        )
        self.connection.commit()

    @_synchronized
    def insert_geolocation(
        self, fused_id: int, now: float, x: float, y: float,
        rms_residual_deg: float, crossing_quality: float,
    ) -> None:
        self.connection.execute(
            "INSERT INTO geolocation_solutions(fused_emission_id, timestamp, x, y, "
            "rms_residual_deg, crossing_quality) VALUES(?, ?, ?, ?, ?, ?)",
            (fused_id, now, x, y, rms_residual_deg, crossing_quality),
        )
        self.connection.commit()

    @_synchronized
    def active_emissions(self) -> list[sqlite3.Row]:
        return self.connection.execute(
            "SELECT id, timestamp_start, fusion_score, intercept_count "
            "FROM fused_emissions WHERE status='active' ORDER BY id DESC"
        ).fetchall()

    @_synchronized
    def emission_history(self) -> list[sqlite3.Row]:
        """Devuelve emisiones fusionadas para elegir un historial de localización."""
        return self.connection.execute(
            "SELECT f.id, f.timestamp_start, f.timestamp_end, f.status, "
            "f.fusion_score, f.intercept_count, COUNT(g.id) AS solution_count "
            "FROM fused_emissions AS f "
            "LEFT JOIN geolocation_solutions AS g ON g.fused_emission_id = f.id "
            "GROUP BY f.id ORDER BY f.timestamp_start DESC, f.id DESC"
        ).fetchall()

    @_synchronized
    def geolocation_history(self, fused_emission_id: int | None = None) -> list[sqlite3.Row]:
        """Lee soluciones históricas de una emisión concreta o de todas si se omite."""
        query = (
            "SELECT id, fused_emission_id, timestamp, x, y, rms_residual_deg, crossing_quality "
            "FROM geolocation_solutions"
        )
        if fused_emission_id is not None:
            query += " WHERE fused_emission_id = ?"
            return self.connection.execute(
                query + " ORDER BY timestamp", (fused_emission_id,)
            ).fetchall()
        return self.connection.execute(query + " ORDER BY timestamp").fetchall()

    @_synchronized
    def clear_simulation_history(self) -> None:
        """Borra solo resultados de simulación, preservando configuración y entidades."""
        with self.connection:
            self.connection.execute("DELETE FROM geolocation_solutions")
            self.connection.execute("DELETE FROM fused_intercept_members")
            self.connection.execute("DELETE FROM fused_emissions")
            self.connection.execute("DELETE FROM intercepts")
            self.connection.execute("DELETE FROM transmissions")

    @_synchronized
    def counts(self) -> dict[str, int]:
        return {
            table: int(self.connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
            for table in ("transmissions", "intercepts", "fused_emissions", "geolocation_solutions")
        }

    @_synchronized
    def close(self) -> None:
        self.connection.close()
