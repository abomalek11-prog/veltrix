"""VELTRIX prediction API.

Run (PowerShell, from the project root):
    python -m veltrix.serving                 # http://127.0.0.1:8000/docs

Endpoints:
    GET  /health                   liveness: the process answers
    GET  /ready                    readiness: every REQUIRED model is loaded
    GET  /metrics                  Prometheus metrics (docs/13)
    GET  /v1/models                which version of each model is served, and why not
    POST /v1/forecast/demand       zone inflow forecast, 1 h and/or 24 h ahead
    POST /v1/maintenance/pump-risk probability that a pump fails within 7 days
    POST /v1/leak/check            leak score and alarm for one zone-hour

Liveness and readiness are separate on purpose: a process that is up but has
no model must not get traffic (readiness fails), and it must not be killed
and restarted in a loop either (liveness passes). Kubernetes uses them this way.
"""

from __future__ import annotations

import logging
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST

from veltrix import __version__
from veltrix.serving.features import FeatureError, forecast_features, leak_features, zones_of
from veltrix.serving.metrics import UNMATCHED, ServiceMetrics
from veltrix.serving.model_store import LoadedModel, ModelStore, load_serving_config
from veltrix.serving.prediction_log import PredictionLog
from veltrix.serving.schemas import (
    ForecastPoint,
    ForecastRequest,
    ForecastResponse,
    LeakCheckRequest,
    LeakCheckResponse,
    ModelRef,
    PumpRiskRequest,
    PumpRiskResponse,
)

logger = logging.getLogger("veltrix.serving")

DEFAULT_CONFIG = Path("configs/serving.yaml")
FORECAST_KEYS = {1: "demand-h1", 24: "demand-h24"}
PUMP_KEY = "pump-failure"
DASHBOARD = Path(__file__).resolve().parents[3] / "dashboard" / "index.html"
LEAK_KEY = "leak-detector"


def create_app(store: ModelStore | None = None, config_path: Path = DEFAULT_CONFIG) -> FastAPI:
    """App factory. Tests pass a store; the real service loads one from the registry."""
    metrics = ServiceMetrics()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if store is None:
            app.state.store = ModelStore.from_environment(load_serving_config(config_path))
        else:
            app.state.store = store
        zones = {
            z
            for key in FORECAST_KEYS.values()
            if (m := app.state.store.get(key)) and m.ready
            for z in zones_of(m.feature_names)
        }
        metrics.set_models(app.state.store, zones)
        app.state.prediction_log = PredictionLog.from_environment()
        yield
        if app.state.prediction_log:
            app.state.prediction_log.close()

    app = FastAPI(
        title="VELTRIX API",
        version=__version__,
        description="Water network forecasts and pump risk. "
        "All models are trained on SIMULATED data.",
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        # Request id: lets one request be followed through the service and
        # prediction logs. The caller's id is kept if it sent one.
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        request.state.request_id = request_id
        status = 500  # what the client gets if the endpoint raises
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
            status = response.status_code
        finally:
            seconds = time.perf_counter() - t0
            # The route TEMPLATE. The raw path is chosen by the caller, so as a
            # label it would let anyone create unlimited time series.
            route = getattr(request.scope.get("route"), "path", UNMATCHED)
            if route != "/metrics":  # do not measure the measuring
                metrics.requests.labels(route, str(status)).inc()
                metrics.latency.labels(route).observe(seconds)
        ms = seconds * 1000
        response.headers["x-request-id"] = request_id
        response.headers["x-process-time-ms"] = f"{ms:.1f}"
        logger.info(
            "request_id=%s method=%s path=%s status=%s ms=%.1f",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
            ms,
        )
        return response

    def _store(request: Request) -> ModelStore:
        return request.app.state.store

    def _model(request: Request, key: str) -> LoadedModel:
        m = _store(request).get(key)
        if m is None or not m.ready:
            reason = m.reason if m else f"model {key!r} is not configured"
            raise HTTPException(status_code=503, detail={"model": key, "reason": reason})
        return m

    @app.get("/health", tags=["ops"])
    def health() -> dict:
        return {"status": "ok", "version": __version__}

    @app.get("/ready", tags=["ops"])
    def ready(request: Request):
        s = _store(request)
        body = {
            "ready": s.ready,
            "models": {k: m.ready for k, m in s.models.items()},
        }
        return JSONResponse(body, status_code=200 if s.ready else 503)

    if DASHBOARD.is_file():
        # The operations page (docs/16). Served from here, it has the same origin
        # as the API and can call it. Not in the container image.
        @app.get("/dashboard/", include_in_schema=False)
        def dashboard() -> FileResponse:
            return FileResponse(DASHBOARD, media_type="text/html")

    @app.get("/metrics", tags=["ops"], include_in_schema=False)
    def prometheus() -> Response:
        return Response(metrics.render(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/v1/models", tags=["ops"])
    def models(request: Request) -> list[dict]:
        return [m.describe() for m in _store(request).models.values()]

    @app.post("/v1/forecast/demand", response_model=ForecastResponse, tags=["forecasting"])
    def forecast(req: ForecastRequest, request: Request) -> ForecastResponse:
        loaded = {h: _model(request, FORECAST_KEYS[h]) for h in req.horizons_h}
        points = []
        for h, m in loaded.items():
            zones = zones_of(m.feature_names)
            if req.zone not in zones:
                raise HTTPException(422, detail=f"unknown zone {req.zone!r}; known: {zones}")
            try:
                x = forecast_features(req.zone, req.origin, req.history, h, m.feature_names)
            except FeatureError as exc:
                raise HTTPException(422, detail=str(exc)) from exc
            value = round(float(m.model.predict(x)[0]), 3)
            metrics.forecast.labels(req.zone, str(h)).set(value)
            if request.app.state.prediction_log:
                request.app.state.prediction_log.write(
                    request_id=request.state.request_id,
                    model=m.entry.registered_name,
                    version=m.version,
                    zone=req.zone,
                    origin=req.origin,
                    horizon_h=h,
                    prediction=value,
                    features=x,
                )
            points.append(
                ForecastPoint(
                    horizon_h=h,
                    target_time=pd.Timestamp(req.origin) + pd.Timedelta(hours=h),
                    flow_m3h=value,
                    model=ModelRef(name=m.entry.registered_name, version=m.version),
                )
            )
        metrics.observe_missing("/v1/forecast/demand", req.history)
        return ForecastResponse(zone=req.zone, origin=req.origin, forecasts=points)

    @app.post("/v1/maintenance/pump-risk", response_model=PumpRiskResponse, tags=["maintenance"])
    def pump_risk(req: PumpRiskRequest, request: Request) -> PumpRiskResponse:
        m = _model(request, PUMP_KEY)
        row = req.features.model_dump()
        x = pd.DataFrame([[row.get(c) for c in m.feature_names]], columns=m.feature_names)
        x = x.astype(float)  # None -> NaN, as in training
        proba = float(m.model.predict_proba(x)[0, 1])
        threshold = float(m.tags["alert_threshold"])
        alert = proba > threshold  # strictly above, as in the evaluation
        metrics.pump_checks.labels(str(alert).lower()).inc()
        return PumpRiskResponse(
            pump_id=req.pump_id,
            origin=req.origin,
            failure_probability=round(proba, 5),
            alert=alert,
            alert_threshold=threshold,
            horizon_days=int(m.tags["horizon_days"]),
            model=ModelRef(name=m.entry.registered_name, version=m.version),
        )

    @app.post("/v1/leak/check", response_model=LeakCheckResponse, tags=["leak detection"])
    def leak_check(req: LeakCheckRequest, request: Request) -> LeakCheckResponse:
        m = _model(request, LEAK_KEY)
        try:
            x = leak_features(req.zone, req.origin, req.flow, req.pressure)
        except FeatureError as exc:
            raise HTTPException(422, detail=str(exc)) from exc
        out = m.model.predict(x[m.feature_names])
        score, alarm = round(float(out["score"].iloc[0]), 5), bool(out["alarm"].iloc[0])
        zone = metrics.zone(req.zone)
        metrics.leak_checks.labels(zone, str(alarm).lower()).inc()
        metrics.leak_score.labels(zone).set(score)
        metrics.observe_missing("/v1/leak/check", req.flow)
        features = {k: (None if pd.isna(v) else round(float(v), 5)) for k, v in x.iloc[0].items()}
        return LeakCheckResponse(
            zone=req.zone,
            origin=req.origin,
            score=score,
            alarm_threshold=float(m.tags["alarm_threshold"]),
            alarm=alarm,
            detector=m.tags["detector"],
            features=features,
            model=ModelRef(name=m.entry.registered_name, version=m.version),
        )

    return app
