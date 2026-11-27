"""Reloj de simulación, observaciones de sensores y ciclo de vida de emisiones."""

from __future__ import annotations

import math
import random
import time
from collections import defaultdict
from dataclasses import dataclass

from .config import AppConfig
from .database import Database
from .fusion import CorrelationScore, score_candidate
from .geolocation import solve_bearings
from .models import Emitter, Intercept, RFMetadata, Sensor


@dataclass
class ActiveTrace:
    """Bearing volátil dibujado para un sensor y una emisión fusionada."""

    sensor_id: int
    bearing: float
    fused_emission_id: int


class SimulationEngine:
    """Genera episodios RF y fusiona únicamente interceptaciones activas."""

    def __init__(self, database: Database, config: AppConfig) -> None:
        self.database = database
        self.config = config
        self.config.validate()
        self.sensors, self.emitters = database.sync_entities(config)
        self.sensors_by_id = {sensor.id: sensor for sensor in self.sensors}
        self.fused_members: dict[int, list[Intercept]] = {}
        self.group_transmissions: dict[int, set[int]] = defaultdict(set)
        self.transmission_groups: dict[int, set[int]] = defaultdict(set)
        self.active_lobs: dict[int, list[ActiveTrace]] = {}
        self.transmission_emitters: dict[int, Emitter] = {}
        self.running = True
        self.started = True
        self._paused_at: float | None = None
        self._last_position_save = time.monotonic()
        self._last_correlation: dict[int, CorrelationScore] = {}

    def tick(self, dt: float) -> None:
        """Avanza el escenario por dt segundos de reloj real."""
        if not self.running:
            return
        dt = min(max(dt, 0.0), 0.5)
        wall_now = time.time()
        mono_now = time.monotonic()
        for emitter in self.emitters:
            emitter.move(dt)
            if emitter.transmitting and mono_now >= emitter.transmission_end:
                self._end_transmission(emitter, wall_now)
            if not emitter.transmitting and emitter.transmit_probability > 0:
                start_probability = 1.0 - (1.0 - emitter.transmit_probability) ** dt
                if random.random() < start_probability:
                    self._start_transmission(emitter, wall_now, mono_now)
        self._refresh_active_bearings(wall_now)
        if mono_now - self._last_position_save >= 1.0:
            self.database.update_emitter_positions(self.emitters)
            self._last_position_save = mono_now

    def start(self) -> None:
        """Inicia o reanuda el escenario después de una parada explícita."""
        self.started = True
        self.set_running(True)

    def set_running(self, running: bool) -> None:
        """Pausa el reloj sin consumir la duración restante de transmisiones."""
        if running == self.running:
            return
        if not running:
            self._paused_at = time.monotonic()
        else:
            if self._paused_at is not None:
                paused_duration = time.monotonic() - self._paused_at
                for emitter in self.emitters:
                    if emitter.transmitting:
                        emitter.transmission_end += paused_duration
            self._paused_at = None
        self.running = running

    def _start_transmission(self, emitter: Emitter, wall_now: float, mono_now: float) -> None:
        duration = random.uniform(2.0, 12.0)
        transmission_id = self.database.start_transmission(emitter, wall_now, duration)
        emitter.transmission_id = transmission_id
        emitter.transmission_end = mono_now + duration
        self.active_lobs[transmission_id] = []
        self.transmission_emitters[transmission_id] = emitter

        # Cada sensor crea una medición independiente, con tiempo, RF y AoA ruidosos.
        for sensor in self.sensors:
            timestamp_start = wall_now + random.uniform(-0.12, 0.12)
            timestamp_end = wall_now + duration + random.uniform(-0.12, 0.12)
            bearing = self._measure_bearing(sensor, emitter)
            observation = self._observe_rf(emitter.metadata)
            intercept = Intercept(
                id=0,
                sensor_id=sensor.id,
                transmission_id=transmission_id,
                timestamp_start=timestamp_start,
                timestamp_end=timestamp_end,
                bearing=bearing,
                duration=max(0.1, timestamp_end - timestamp_start),
                rf=observation,
            )
            intercept.id = self.database.insert_intercept(intercept)
            fused_id = self._correlate(intercept, wall_now)
            self.active_lobs[transmission_id].append(
                ActiveTrace(sensor.id, bearing, fused_id)
            )

    def _measure_bearing(self, sensor: Sensor, emitter: Emitter) -> float:
        dx, dy = emitter.x - sensor.x, emitter.y - sensor.y
        true_bearing = math.degrees(math.atan2(dx, -dy)) % 360.0
        error = random.uniform(-sensor.angular_error_deg, sensor.angular_error_deg)
        # Evita una observación accidentalmente perfecta al nivel de precisión usado.
        if abs(error) < 1e-6:
            error = min(sensor.angular_error_deg, 0.01)
        return (true_bearing + error) % 360.0

    def _observe_rf(self, profile: RFMetadata) -> dict[str, object]:
        noise = self.config.metadata_noise_pct / 100.0
        observed = profile.as_dict()
        for name, value in tuple(observed.items()):
            if isinstance(value, bool):
                if random.random() < noise:
                    observed[name] = not value
            elif isinstance(value, int):
                if name in {"length", "crc_errors"}:
                    delta = round(random.uniform(-noise, noise) * max(abs(value), 1))
                    observed[name] = max(0, value + delta)
                elif random.random() < noise:
                    observed[name] = value + random.choice((-1, 1))
            elif isinstance(value, float):
                observed[name] = value * (1.0 + random.uniform(-noise, noise))
            elif isinstance(value, str) and random.random() < noise:
                observed[name] = "Uncertain"
        # Potencia es dBm y las pequeñas desviaciones se expresan como dB.
        observed["power"] = float(profile.power) + random.uniform(
            -abs(profile.power) * noise, abs(profile.power) * noise
        )
        return observed

    def _refresh_active_bearings(self, now: float) -> None:
        """Muestrea bearings nuevos para que las LOB visuales sigan a blancos móviles."""
        for transmission_id, traces in self.active_lobs.items():
            emitter = self.transmission_emitters.get(transmission_id)
            if emitter is None:
                continue
            for trace in traces:
                sensor = self.sensors_by_id.get(trace.sensor_id)
                if sensor is None:
                    continue
                trace.bearing = self._measure_bearing(sensor, emitter)
                for intercept in self.fused_members.get(trace.fused_emission_id, []):
                    if (intercept.transmission_id == transmission_id
                            and intercept.sensor_id == trace.sensor_id):
                        intercept.bearing = trace.bearing

        # Cada punto es una solución histórica derivada de bearings observados,
        # no de las posiciones reales de los emisores.
        for fused_id, members in self.fused_members.items():
            self._record_geolocation(fused_id, members, now)

    def _record_geolocation(self, fused_id: int, members: list[Intercept], now: float) -> None:
        if len(members) < 2:
            return
        solution = solve_bearings(members, self.sensors_by_id)
        if solution is not None:
            self.database.insert_geolocation(
                fused_id, now, solution.x, solution.y,
                solution.rms_residual_deg, solution.crossing_quality,
            )

    def _correlate(self, intercept: Intercept, now: float) -> int:
        best_id: int | None = None
        best_score: CorrelationScore | None = None
        for fused_id, members in self.fused_members.items():
            if any(member.sensor_id == intercept.sensor_id for member in members):
                continue
            score = score_candidate(intercept, members, self.config.fusion, self.sensors_by_id)
            if best_score is None or score.total > best_score.total:
                best_id, best_score = fused_id, score

        if best_id is None or best_score is None or best_score.total < self.config.fusion.threshold:
            best_id = self.database.create_fused_emission(now)
            self.fused_members[best_id] = []
            best_score_value = 100.0
        else:
            best_score_value = best_score.total
            self._last_correlation[best_id] = best_score

        self.database.add_fused_member(best_id, intercept.id, best_score_value)
        self.fused_members[best_id].append(intercept)
        self.group_transmissions[best_id].add(intercept.transmission_id)
        self.transmission_groups[intercept.transmission_id].add(best_id)

        self._record_geolocation(best_id, self.fused_members[best_id], now)
        return best_id

    def _end_transmission(self, emitter: Emitter, now: float) -> None:
        transmission_id = emitter.transmission_id
        if transmission_id is None:
            return
        self.database.end_transmission(transmission_id, now)
        self.active_lobs.pop(transmission_id, None)
        self.transmission_emitters.pop(transmission_id, None)
        for fused_id in self.transmission_groups.pop(transmission_id, set()):
            related_transmissions = self.group_transmissions.get(fused_id, set())
            related_transmissions.discard(transmission_id)
            if not related_transmissions:
                self.database.end_fused_emission(fused_id, now)
                self.group_transmissions.pop(fused_id, None)
                self.fused_members.pop(fused_id, None)
                self._last_correlation.pop(fused_id, None)
        emitter.transmission_id = None
        emitter.transmission_end = 0.0

    def stop(self) -> None:
        """Detiene el escenario y cierra sus intervalos activos en la base de datos."""
        self.set_running(False)
        now = time.time()
        for emitter in self.emitters:
            if emitter.transmitting:
                self._end_transmission(emitter, now)
        self.database.update_emitter_positions(self.emitters)
        self.started = False
        self._paused_at = None

    def clear_history(self) -> None:
        """Detiene el escenario y elimina resultados previos, no la configuración."""
        self.stop()
        self.database.clear_simulation_history()
        self.fused_members.clear()
        self.group_transmissions.clear()
        self.transmission_groups.clear()
        self.active_lobs.clear()
        self.transmission_emitters.clear()
        self._last_correlation.clear()

    def replace_config(self, config: AppConfig) -> None:
        """Cierra transmisiones del escenario anterior y aplica nuevos parámetros."""
        config.validate()
        was_started = self.started
        was_running = self.running
        self.stop()
        self.config = config
        self.database.save_config(config)
        self.sensors, self.emitters = self.database.sync_entities(config)
        self.sensors_by_id = {sensor.id: sensor for sensor in self.sensors}
        self.fused_members.clear()
        self.group_transmissions.clear()
        self.transmission_groups.clear()
        self.active_lobs.clear()
        self.transmission_emitters.clear()
        self._last_correlation.clear()
        self.started = was_started
        self.running = was_running
        self._paused_at = time.monotonic() if was_started and not was_running else None
