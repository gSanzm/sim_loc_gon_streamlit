import unittest
from concurrent.futures import ThreadPoolExecutor

from sigint_sim.config import AppConfig
from sigint_sim.database import Database


class SessionStorageTests(unittest.TestCase):
    def test_memory_databases_are_isolated_between_sessions(self) -> None:
        first = Database(":memory:")
        second = Database(":memory:")
        try:
            first.save_config(AppConfig(metadata_noise_pct=12.0))

            self.assertEqual(first.load_config().metadata_noise_pct, 12.0)
            self.assertIsNone(second.load_config())
        finally:
            first.close()
            second.close()

    def test_database_operations_are_safe_across_threads(self) -> None:
        database = Database(":memory:")
        try:
            def read_and_write(index: int) -> dict[str, int]:
                database.save_config(AppConfig(metadata_noise_pct=float(index % 50)))
                self.assertIsNotNone(database.load_config())
                return database.counts()

            with ThreadPoolExecutor(max_workers=8) as executor:
                results = list(executor.map(read_and_write, range(100)))

            self.assertEqual(len(results), 100)
            self.assertTrue(all(result == database.counts() for result in results))
        finally:
            database.close()


if __name__ == "__main__":
    unittest.main()
