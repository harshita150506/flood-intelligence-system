"""Unit and ASGI integration tests for the Flood Intelligence System."""

import asyncio
from datetime import datetime
import json
import sys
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
        # 25 readings: 10.0, 10.1, ..., 12.4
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
        # rolling_mean_3h uses t-1, t-2, t-3 => (12.3 + 12.2 + 12.1) / 3 = 12.2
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

        # Rapid surge below 18m still triggers MODERATE alert
        surge = assess_flood_risk(15.0, 15.4, 16.2)
        self.assertEqual(surge.risk_level, "MODERATE")
        self.assertEqual(surge.alert_status, "RAPID SURGE ALERT")
        self.assertEqual(classify_trend(1.2), "RISING RAPIDLY")


class ApiIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        service.load()
        cls.app = create_app()

    def test_health_and_metadata_endpoints(self):
        status, headers, health = asyncio.run(call_asgi(self.app, "GET", "/health"))
        self.assertEqual(status, 200)
        self.assertEqual(health["status"], "healthy")
        self.assertTrue(health["model_1h_loaded"])
        self.assertTrue(health["model_3h_loaded"])
        self.assertIn("x-request-id", headers)
        self.assertIn("x-process-time-ms", headers)

        status, _, scenarios = asyncio.run(call_asgi(self.app, "GET", "/api/scenarios"))
        self.assertEqual(status, 200)
        self.assertEqual(len(scenarios["scenarios"]), 4)

        status, _, metrics = asyncio.run(call_asgi(self.app, "GET", "/api/models/metrics"))
        self.assertEqual(status, 200)
        self.assertGreater(metrics["model_1h"]["r2_score"], 0.99)
        self.assertGreater(metrics["model_3h"]["r2_score"], 0.99)

    def test_scenario_prediction_preserves_surge_trajectory(self):
        status, _, res = asyncio.run(
            call_asgi(self.app, "POST", "/api/predict", {"scenario_id": "EXTREME"})
        )
        self.assertEqual(status, 200)
        self.assertEqual(res["flood_risk_level"], "CRITICAL")
        self.assertGreater(res["predicted_water_level_3h"], res["current_water_level"])
        self.assertEqual(len(res["observed_history"]), 12)
        self.assertGreater(len(res["top_drivers"]), 0)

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

        # Negative water level rejected by Pydantic validation
        bad_status, _, _ = asyncio.run(
            call_asgi(self.app, "POST", "/api/predict", {"water_level": -2.5})
        )
        self.assertEqual(bad_status, 422)

        # Empty body rejected with 400
        empty_status, _, _ = asyncio.run(call_asgi(self.app, "POST", "/api/predict", {}))
        self.assertEqual(empty_status, 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)
