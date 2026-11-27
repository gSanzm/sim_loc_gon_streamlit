import math
import unittest

from sigint_sim.config import FusionConfig
from sigint_sim.fusion import score_pair
from sigint_sim.geolocation import ray_endpoint, solve_bearings
from sigint_sim.models import Intercept, RFMetadata, Sensor


def bearing_to(source: tuple[float, float], target: tuple[float, float]) -> float:
    return math.degrees(math.atan2(target[0] - source[0], source[1] - target[1])) % 360


def make_intercept(sensor_id: int, bearing: float, transmission_id: int = 1) -> Intercept:
    return Intercept(
        id=sensor_id,
        sensor_id=sensor_id,
        transmission_id=transmission_id,
        timestamp_start=100.0,
        timestamp_end=106.0,
        bearing=bearing,
        duration=6.0,
        rf=RFMetadata.random_profile(1).as_dict(),
    )


class GeolocationTests(unittest.TestCase):
    def test_ray_endpoint_uses_the_same_bearing_direction_as_geolocation(self) -> None:
        sensor = Sensor(1, "S1", 500.0, 500.0, 1.0)
        endpoint = ray_endpoint(sensor, 45.0, 1000.0)

        self.assertAlmostEqual(endpoint[0], 1000.0)
        self.assertAlmostEqual(endpoint[1], 0.0)

    def test_intersects_noisy_bearings_from_sensor_positions(self) -> None:
        target = (500.0, 500.0)
        sensors = {
            1: Sensor(1, "S1", 100.0, 100.0, 1.0),
            2: Sensor(2, "S2", 900.0, 100.0, 1.0),
        }
        intercepts = [
            make_intercept(1, bearing_to((100.0, 100.0), target) + 1.0),
            make_intercept(2, bearing_to((900.0, 100.0), target) - 1.0),
        ]
        solution = solve_bearings(intercepts, sensors)
        self.assertIsNotNone(solution)
        self.assertAlmostEqual(solution.x, target[0], delta=15.0)
        self.assertAlmostEqual(solution.y, target[1], delta=15.0)
        self.assertGreater(solution.crossing_quality, 0)

    def test_rejects_parallel_bearings(self) -> None:
        sensors = {
            1: Sensor(1, "S1", 100.0, 100.0, 1.0),
            2: Sensor(2, "S2", 900.0, 100.0, 1.0),
        }
        result = solve_bearings(
            [make_intercept(1, 90.0), make_intercept(2, 90.0)], sensors
        )
        self.assertIsNone(result)


class CorrelationTests(unittest.TestCase):
    def test_uses_rf_and_observations_not_transmission_identifier(self) -> None:
        profile = RFMetadata.random_profile(1).as_dict()
        sensors = {
            1: Sensor(1, "S1", 100.0, 100.0, 2.0),
            2: Sensor(2, "S2", 900.0, 100.0, 2.0),
        }
        left = make_intercept(1, bearing_to((100.0, 100.0), (500.0, 600.0)), 4)
        right = make_intercept(2, bearing_to((900.0, 100.0), (500.0, 600.0)), 999)
        left.rf = profile.copy()
        right.rf = profile.copy()
        score = score_pair(left, right, FusionConfig(), sensors)
        self.assertGreaterEqual(score.total, 85.0)
        self.assertEqual(score.components["frequency"], 100.0)

    def test_large_frequency_mismatch_reduces_score(self) -> None:
        sensors = {
            1: Sensor(1, "S1", 100.0, 100.0, 2.0),
            2: Sensor(2, "S2", 900.0, 100.0, 2.0),
        }
        left = make_intercept(1, 135.0)
        right = make_intercept(2, 225.0)
        right.rf = left.rf.copy()
        right.rf["frequency"] = float(right.rf["frequency"]) + 20.0
        score = score_pair(left, right, FusionConfig(), sensors)
        self.assertEqual(score.components["frequency"], 0.0)
        self.assertLess(score.total, 85.0)


if __name__ == "__main__":
    unittest.main()
