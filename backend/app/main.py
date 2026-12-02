"""FastAPI application factory, middleware, REST API, and static frontend serving."""

from contextlib import asynccontextmanager
import time
from typing import Any, Dict
import uuid

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.schemas import (
    FloodPredictRequest,
    FloodPredictResponse,
    ModelMetricsResponse,
    TelemetryIngestRequest,
    TelemetryIngestResponse,
)
from app.services.prediction_service import service


@asynccontextmanager
async def lifespan(_app: FastAPI):
    service.load()
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.app_name,
        description=(
            "AI-Enabled Integrated Flood Intelligence and Preventive Response Platform "
            "for the Godavari Basin (Polavaram Telemetry Station) with SQL persistence."
        ),
        version=settings.app_version,
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["X-Request-Id", "X-Process-Time-Ms"],
    )

    @app.middleware("http")
    async def attach_observability_headers(request: Request, call_next):
        request_id = request.headers.get("X-Request-Id") or str(uuid.uuid4())[:8]
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        response.headers["X-Request-Id"] = request_id
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
        return response

    @app.exception_handler(HTTPException)
    async def http_exception_handler(_request: Request, exc: HTTPException):
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "success": False,
                "error": {
                    "code": f"HTTP_{exc.status_code}",
                    "message": str(exc.detail),
                },
            },
        )

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return service.health_status()

    @app.get("/api/stations")
    def list_stations():
        return {"stations": service.list_stations()}

    @app.get("/api/telemetry/latest", response_model=FloodPredictResponse)
    def latest_telemetry():
        try:
            return service.get_latest_telemetry()
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/api/telemetry/ingest", response_model=TelemetryIngestResponse, status_code=201)
    def ingest_telemetry(payload: TelemetryIngestRequest):
        try:
            return service.ingest_telemetry(payload)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/api/scenarios")
    def list_scenarios():
        return {"scenarios": service.list_scenarios()}

    @app.get("/api/models/metrics", response_model=ModelMetricsResponse)
    def model_metrics():
        try:
            return service.get_model_metrics()
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/api/audit-log")
    def audit_log():
        return {"entries": service.get_audit_log()}

    @app.get("/api/alerts")
    def list_alerts():
        return {"alerts": service.list_alerts()}

    @app.patch("/api/alerts/{alert_id}/acknowledge")
    def acknowledge_alert(alert_id: int):
        updated = service.acknowledge_alert(alert_id)
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Alert {alert_id} not found.")
        return {"alert": updated}

    @app.post("/api/predict", response_model=FloodPredictResponse)
    @app.post("/predict", response_model=FloodPredictResponse)
    def predict(payload: FloodPredictRequest):
        try:
            return service.predict(payload)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    if settings.frontend_dir.exists():
        @app.get("/", include_in_schema=False)
        def serve_index():
            return FileResponse(settings.frontend_dir / "index.html")

        app.mount("/", StaticFiles(directory=str(settings.frontend_dir)), name="frontend")

    return app


app = create_app()
