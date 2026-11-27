import random
import math
import tempfile
import time
import unittest
from pathlib import Path

from sigint_sim.config import AppConfig, EmitterConfig, SensorConfig
from sigint_sim.database import Database
from sigint_sim.engine import SimulationEngine
from sigint_sim.models import RF_FIELDS


class SimulationEngineTests(unittest.TestCase):
    def test_each_episode_gets_a_new_fused_emission_and_stored_solution(self) -> None:
        random.seed(4)
        with tempfile.TemporaryDirectory() as folder:
            database = Database(Path(folder) / "scenario.sqlite3")
            config = AppConfig(
                sensors=[
                    SensorConfig(100.0, 100.0, 2.0),
                    SensorConfig(900.0, 100.0, 2.0),
                ],
                emitters=[EmitterConfig(0.0, 0.0)],
            )
            engine = SimulationEngine(database, config)
            emitter = engine.emitters[0]

            engine._start_transmission(emitter, time.time(), time.monotonic())
            first_ids = [row["id"] for row in database.active_emissions()]
            self.assertEqual(len(first_ids), 1)
            self.assertEqual(database.counts()["intercepts"], 2)
            self.assertGreaterEqual(database.counts()["geolocation_solutions"], 1)
            engine.stop()

            engine._start_transmission(emitter, time.time(), time.monotonic())
            second_ids = [row["id"] for row in database.active_emissions()]
            self.assertEqual(len(second_ids), 1)
            self.assertNotEqual(first_ids[0], second_ids[0])
            self.assertEqual(database.counts()["fused_emissions"], 2)
            self.assertEqual(database.counts()["intercepts"], 4)
            engine.stop()
            database.close()

    def test_sensor_bearing_has_nonzero_measurement_error(self) -> None:
        random.seed(10)
        with tempfile.TemporaryDirectory() as folder:
            database = Database(Path(folder) / "scenario.sqlite3")
            config = AppConfig(
                sensors=[
                    SensorConfig(100.0, 100.0, 2.0),
                    SensorConfig(900.0, 100.0, 2.0),
                ],
                emitters=[EmitterConfig(0.0, 0.0)],
            )
            engine = SimulationEngine(database, config)
            sensor, emitter = engine.sensors[0], engine.emitters[0]
            true_bearing = math.degrees(
                math.atan2(emitter.x - sensor.x, sensor.y - emitter.y)
            ) % 360.0
            observed = engine._measure_bearing(sensor, emitter)
            self.assertNotEqual(observed, true_bearing)
            database.close()

    def test_tick_generates_first_transmission_and_required_rf_columns(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            database = Database(Path(folder) / "scenario.sqlite3")
            config = AppConfig(
                sensors=[
                    SensorConfig(100.0, 100.0, 1.0),
                    SensorConfig(900.0, 100.0, 1.0),
                ],
                emitters=[EmitterConfig(0.0, 1.0)],
            )
            engine = SimulationEngine(database, config)
            engine.tick(0.2)
            self.assertEqual(database.counts()["transmissions"], 1)
            self.assertEqual(database.counts()["intercepts"], 2)
            columns = {
                row["name"] for row in database.connection.execute(
                    "PRAGMA table_info(intercepts)"
                )
            }
            self.assertTrue(set(RF_FIELDS).issubset(columns))
            engine.stop()
            database.close()

    def test_pause_does_not_consume_active_transmission_duration(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            database = Database(Path(folder) / "scenario.sqlite3")
            config = AppConfig(
                sensors=[SensorConfig(100.0, 100.0), SensorConfig(900.0, 100.0)],
                emitters=[EmitterConfig(0.0, 0.0)],
            )
            engine = SimulationEngine(database, config)
            emitter = engine.emitters[0]
            engine._start_transmission(emitter, time.time(), time.monotonic())
            expected_end = emitter.transmission_end
            initial_position = (emitter.x, emitter.y)
            traces = next(iter(engine.active_lobs.values()))
            initial_bearings = [trace.bearing for trace in traces]
            engine.set_running(False)
            time.sleep(0.02)
            engine.tick(0.5)
            self.assertEqual((emitter.x, emitter.y), initial_position)
            self.assertEqual([trace.bearing for trace in traces], initial_bearings)
            self.assertTrue(emitter.transmitting)
            self.assertFalse(engine.running)
            engine.start()
            self.assertGreater(emitter.transmission_end, expected_end)
            self.assertTrue(engine.started)
            engine.stop()
            self.assertFalse(engine.started)
            database.close()

    def test_live_bearings_follow_emitter_and_share_fused_color_assignment(self) -> None:
        random.seed(41)
        with tempfile.TemporaryDirectory() as folder:
            database = Database(Path(folder) / "scenario.sqlite3")
            config = AppConfig(
                sensors=[
                    SensorConfig(100.0, 100.0, 2.0),
                    SensorConfig(900.0, 100.0, 2.0),
                    SensorConfig(500.0, 900.0, 2.0),
                ],
                emitters=[EmitterConfig(0.0, 0.0)],
            )
            engine = SimulationEngine(database, config)
            emitter = engine.emitters[0]
            emitter.x, emitter.y = 500.0, 500.0
            engine._start_transmission(emitter, time.time(), time.monotonic())
            traces = next(iter(engine.active_lobs.values()))
            self.assertEqual(len({trace.fused_emission_id for trace in traces}), 1)
            initial_bearings = [trace.bearing for trace in traces]
            initial_solution_count = database.counts()["geolocation_solutions"]

            emitter.x = 650.0
            engine._refresh_active_bearings(time.time())
            current_bearings = [trace.bearing for trace in traces]
            self.assertTrue(any(
                abs((after - before + 180.0) % 360.0 - 180.0) > 5.0
                for before, after in zip(initial_bearings, current_bearings)
            ))
            self.assertGreater(
                database.counts()["geolocation_solutions"], initial_solution_count
            )

            engine.stop()
            self.assertFalse(engine.running)
            self.assertEqual(engine.active_lobs, {})
            self.assertEqual(database.active_emissions(), [])
            database.close()

    def test_clear_history_preserves_scenario_configuration_and_entities(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            database = Database(Path(folder) / "scenario.sqlite3")
            config = AppConfig(
                sensors=[SensorConfig(100.0, 100.0), SensorConfig(900.0, 100.0)],
                emitters=[EmitterConfig(0.0, 1.0)],
            )
            database.save_config(config)
            engine = SimulationEngine(database, config)
            engine.tick(0.2)
            engine.stop()
            self.assertGreater(database.counts()["transmissions"], 0)

            engine.clear_history()

            self.assertEqual(database.counts(), {
                "transmissions": 0, "intercepts": 0,
                "fused_emissions": 0, "geolocation_solutions": 0,
            })
            self.assertEqual(
                database.connection.execute("SELECT COUNT(*) FROM sensors").fetchone()[0],
                2,
            )
            self.assertEqual(
                database.connection.execute("SELECT COUNT(*) FROM emitters").fetchone()[0],
                1,
            )
            self.assertEqual(len(database.load_config().sensors), 2)
            database.close()

    def test_emission_list_and_location_history_are_filterable_by_fused_id(self) -> None:
        random.seed(19)
        with tempfile.TemporaryDirectory() as folder:
            database = Database(Path(folder) / "scenario.sqlite3")
            config = AppConfig(
                sensors=[SensorConfig(100.0, 100.0), SensorConfig(900.0, 100.0)],
                emitters=[EmitterConfig(0.0, 0.0)],
            )
            engine = SimulationEngine(database, config)
            emitter = engine.emitters[0]
            engine._start_transmission(emitter, time.time(), time.monotonic())
            first_emission = database.active_emissions()[0]["id"]
            engine.stop()
            engine._start_transmission(emitter, time.time(), time.monotonic())
            engine.stop()

            history = database.emission_history()
            self.assertEqual(len(history), 2)
            selected_solutions = database.geolocation_history(first_emission)
            self.assertTrue(selected_solutions)
            self.assertEqual(
                {row["fused_emission_id"] for row in selected_solutions},
                {first_emission},
            )
            database.close()


if __name__ == "__main__":
    unittest.main()
