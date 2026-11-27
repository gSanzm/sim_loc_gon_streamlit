import unittest

from sigint_sim.database import Database


class SessionStorageTests(unittest.TestCase):
    def test_memory_databases_are_isolated_between_sessions(self) -> None:
        first = Database(":memory:")
        second = Database(":memory:")
        try:
            first.connection.execute(
                "INSERT INTO app_settings(name, value) VALUES('session', 'first')"
            )
            first.connection.commit()

            self.assertEqual(
                first.connection.execute(
                    "SELECT value FROM app_settings WHERE name='session'"
                ).fetchone()["value"],
                "first",
            )
            self.assertIsNone(
                second.connection.execute(
                    "SELECT value FROM app_settings WHERE name='session'"
                ).fetchone()
            )
        finally:
            first.close()
            second.close()


if __name__ == "__main__":
    unittest.main()
