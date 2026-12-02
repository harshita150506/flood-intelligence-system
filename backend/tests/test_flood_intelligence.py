"""Unit and ASGI integration tests for the Flood Intelligence System."""

import asyncio
from datetime import datetime
import json
import sys
import tempfile
import unittest
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.main import create_app  # noqa: E402
from app.services.feature_engine import (  # noqa: E402
    FEATURE_COLUMNS,
    build_feature_vector,
    synthesize_recent_series,
)
from app.services.prediction_service import service  # noqa: E402
from app.services.risk_engine import assess_flood_risk, classify_trend  # noqa: E402


async def call_asgi(app, method: str, path: str, body: dict = None):
    """Invoke a FastAPI ASGI app in-process without external HTTP client dependencies."""
    raw_body = json.dumps(body).encode("utf-8") if body is not None else b""
    headers = [(b"host", b"testserver")]
    if body is not None:
        headers.append((b"content-type", b"application/json"))

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method.upper(),
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": headers,
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }

    sent = False
    status_code = 500
    resp_headers = {}
    chunks = []

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": raw_body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message):
        nonlocal status_code, resp_headers
        if message["type"] == "http.response.start":
            status_code = message["status"]
            resp_headers = {
                k.decode("latin1").lower(): v.decode("latin1")
                for k, v in message.get("headers", [])
            }
        elif message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))

    await app(scope, receive, send)
    payload_bytes = b"".join(chunks)
    parsed = json.loads(payload_bytes.decode("utf-8")) if payload_bytes else None
    return status_code, resp_headers, parsed


class FeatureEngineTests(unittest.TestCase):
    def test_feature_vector_exact_29_columns_and_math(self):
        series = [round(10.0 + 0.1 * i, 4) for i in range(25)]
        ts = datetime(2020, 8, 17, 8, 30, 0)
        df = build_feature_vector(series, ts)

        self.assertEqual(list(df.columns), FEATURE_COLUMNS)
        self.assertEqual(df.shape, (1, 29))
        row = df.iloc[0]

        self.assertAlmostEqual(row["River Water Level Telemetry Hourly (meter)"], 12.4)
        self.assertAlmostEqual(row["water_level_lag_1h"], 12.3)
        self.assertAlmostEqual(row["water_level_lag_3h"], 12.1)
        self.assertAlmostEqual(row["water_level_lag_24h"], 10.0)
        self.assertAlmostEqual(row["water_level_change_1h"], 0.1, places=4)
        self.assertAlmostEqual(row["water_level_change_24h"], 2.4, places=4)
        self.assertAlmostEqual(row["rolling_mean_3h"], 12.2, places=4)
        self.assertAlmostEqual(row["rolling_max_24h"], 12.3, places=4)
        self.assertEqual(row["Is_Monsoon"], 1.0)

    def test_synthesize_recent_series_respects_trend(self):
        rising = synthesize_recent_series(20.0, trend_rate_per_hour=0.25, hours=25)
        self.assertEqual(len(rising), 25)
        self.assertEqual(rising[-1], 20.0)
        self.assertLess(rising[0], rising[-1])

    def test_requires_25_readings(self):
        with self.assertRaises(ValueError):
            build_feature_vector([14.0] * 24, datetime(2020, 8, 1, 12, 0, 0))


class RiskEngineTests(unittest.TestCase):
    def test_risk_tiers_and_surge_escalation(self):
        self.assertEqual(assess_flood_risk(14.5, 14.5, 14.5).risk_level, "NORMAL")
        self.assertEqual(assess_flood_risk(18.5, 18.6, 18.7).risk_level, "LOW")
        self.assertEqual(assess_flood_risk(20.2, 20.4, 20.5).risk_level, "MODERATE")
        self.assertEqual(assess_flood_risk(22.1, 22.4, 22.9).risk_level, "HIGH")
        self.assertEqual(assess_flood_risk(24.8, 25.1, 25.6).risk_level, "CRITICAL")

        surge = assess_flood_risk(15.0, 15.4, 16.2)
        self.assertEqual(surge.risk_level, "MODERATE")
        self.assertEqual(surge.alert_status, "RAPID SURGE ALERT")
        self.assertEqual(classify_trend(1.2), "RISING RAPIDLY")


class ApiIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls._db_path = Path(cls._tmpdir.name) / "test_flood.db"
        service.load(database_url=f"sqlite:///{cls._db_path}")
        cls.app = create_app()

    @classmethod
    def tearDownClass(cls):
        cls._tmpdir.cleanup()

    def test_health_and_seeded_sql_database(self):
        status, headers, health = asyncio.run(call_asgi(self.app, "GET", "/health"))
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "healthy")
        self.assertEqual(health["database_dialect"], "sqlite")
        self.assertTrue(health["database_connected"])
        self.assertGreaterEqual(health["telemetry_rows"], 8969)
        self.assertIn("x-request-id", headers)
        self.assertIn("x-process-time-ms", headers)

        status, _, stations = asyncio.run(call_asgi(self.app, "GET", "/api/stations"))
        self.assertEqual(status, 200)
        self.assertEqual(stations["stations"][0]["station_id"], "polavaram")

        status, _, metrics = asyncio.run(call_asgi(self.app, "GET", "/api/models/metrics"))
        self.assertEqual(status, 200)
        self.assertGreater(metrics["model_1h"]["r2_score"], 0.99)
        self.assertGreater(metrics["model_3h"]["r2_score"], 0.99)

    def test_scenario_prediction_persists_audit_and_alert_with_ack(self):
        status, _, res = asyncio.run(
            call_asgi(self.app, "POST", "/api/predict", {"scenario_id": "EXTREME"})
        )
        self.assertEqual(status, 200)
        self.assertEqual(res["flood_risk_level"], "CRITICAL")
        self.assertGreater(res["predicted_water_level_3h"], res["current_water_level"])

        _, _, audit = asyncio.run(call_asgi(self.app, "GET", "/api/audit-log"))
        self.assertGreaterEqual(len(audit["entries"]), 1)

        _, _, alerts = asyncio.run(call_asgi(self.app, "GET", "/api/alerts"))
        self.assertGreaterEqual(len(alerts["alerts"]), 1)
        alert_id = alerts["alerts"][0]["id"]

        ack_status, _, ack_res = asyncio.run(
            call_asgi(self.app, "PATCH", f"/api/alerts/{alert_id}/acknowledge")
        )
        self.assertEqual(ack_status, 200)
        self.assertTrue(ack_res["alert"]["acknowledged"])

    def test_telemetry_ingest_is_idempotent_and_updates_db(self):
        payload = {
            "station_id": "polavaram",
            "water_level": 19.25,
            "recorded_at": "2021-01-01 00:00:00",
        }
        status1, _, res1 = asyncio.run(call_asgi(self.app, "POST", "/api/telemetry/ingest", payload))
        self.assertEqual(status1, 201)
        self.assertTrue(res1["ingested"])
        self.assertFalse(res1["duplicate"])

        # Replaying exact same timestamp is idempotent (no duplicate row)
        status2, _, res2 = asyncio.run(call_asgi(self.app, "POST", "/api/telemetry/ingest", payload))
        self.assertEqual(status2, 201)
        self.assertFalse(res2["ingested"])
        self.assertTrue(res2["duplicate"])
        self.assertEqual(res1["total_station_readings"], res2["total_station_readings"])

    def test_custom_simulation_and_validation(self):
        status, _, res = asyncio.run(
            call_asgi(
                self.app,
                "POST",
                "/api/predict",
                {"water_level": 14.7, "trend_rate_per_hour": 0.0, "is_monsoon": False},
            )
        )
        self.assertEqual(status, 200)
        self.assertEqual(res["flood_risk_level"], "NORMAL")

        bad_status, _, _ = asyncio.run(
            call_asgi(self.app, "POST", "/api/predict", {"water_level": -2.5})
        )
        self.assertEqual(bad_status, 422)

        empty_status, _, _ = asyncio.run(call_asgi(self.app, "POST", "/api/predict", {}))
        self.assertEqual(empty_status, 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)
