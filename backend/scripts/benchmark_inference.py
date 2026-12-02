"""Benchmark script measuring inference latency percentiles and backtest accuracy."""

from pathlib import Path
import statistics
import sys
import tempfile
import time

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.schemas import FloodPredictRequest  # noqa: E402
from app.services.prediction_service import service  # noqa: E402


def main() -> None:
    print("Loading models and Polavaram telemetry dataset...")
    with tempfile.TemporaryDirectory() as tmpdir:
        service.load(database_url=f"sqlite:///{Path(tmpdir) / 'bench.db'}")
        if not service.is_ready:
            raise SystemExit("ERROR: Service failed to load models or dataset.")

        service.predict(FloodPredictRequest(scenario_id="NORMAL"))

        latencies_ms = []
        scenarios = ["NORMAL", "RAPID_RISE", "HIGH_WATER", "EXTREME"]
        iterations = 40

        for i in range(iterations):
            sid = scenarios[i % len(scenarios)]
            t0 = time.perf_counter()
            res = service.predict(FloodPredictRequest(scenario_id=sid))
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        latencies_ms.sort()
        p50 = statistics.median(latencies_ms)
        p95 = latencies_ms[int(0.95 * len(latencies_ms)) - 1]
        p99 = latencies_ms[int(0.99 * len(latencies_ms)) - 1]

        metrics = service.get_model_metrics()
        print("\n=== Inference Latency Benchmark (40 end-to-end predictions + SQL audit write) ===")
        print(f"p50 : {p50:.2f} ms")
        print(f"p95 : {p95:.2f} ms")
        print(f"p99 : {p99:.2f} ms")
        print(f"Last risk check ({res['scenario_id']}): {res['flood_risk_level']} -> {res['predicted_water_level_3h']} m")

        print("\n=== Chronological Held-Out Backtest Metrics ===")
        print(f"Test records: {metrics['test_records']:,} ({metrics['test_period_start']} to {metrics['test_period_end']})")
        for key in ("model_1h", "model_3h"):
            m = metrics[key]
            print(
                f"{m['horizon']:15s} | MAE={m['mae_meters']:.4f} m | "
                f"RMSE={m['rmse_meters']:.4f} m | R2={m['r2_score']:.4f} | "
                f"P95 Err={m['p95_abs_error_meters']:.4f} m"
            )


if __name__ == "__main__":
    main()
