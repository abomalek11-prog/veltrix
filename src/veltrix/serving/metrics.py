"""Prometheus metrics of the prediction API, exposed at GET /metrics (docs/13).

Two rules shape this file:
- Bounded labels. Prometheus keeps one time series per label combination, so
  a label must never carry free text from a request. Paths are recorded as
  route templates, and a zone no model knows is recorded as "other".
- One registry per app, not the global one: tests create many apps, and a
  global registry would mix their counts or refuse duplicate names.

The counters live in process memory. Run ONE uvicorn worker per container and
scale with containers, or each scrape would see a random worker's numbers.
"""

from __future__ import annotations

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest
from prometheus_client.platform_collector import PlatformCollector
from prometheus_client.process_collector import ProcessCollector

from veltrix.serving.model_store import ModelStore

# Measured medians are 9 ms (leak) and 44 ms (forecast): finer buckets around them.
LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)
MISSING_BUCKETS = (0.0, 0.01, 0.05, 0.1, 0.15, 0.2, 0.25)
UNMATCHED = "unmatched"
OTHER = "other"


class ServiceMetrics:
    def __init__(self) -> None:
        self.registry = r = CollectorRegistry()
        ProcessCollector(registry=r)  # memory and CPU; Linux only
        PlatformCollector(registry=r)
        self.requests = Counter(
            "veltrix_http_requests",
            "Requests by route and status.",
            ["route", "status"],
            registry=r,
        )
        self.latency = Histogram(
            "veltrix_http_request_duration_seconds",
            "Request duration.",
            ["route"],
            buckets=LATENCY_BUCKETS,
            registry=r,
        )
        self.model_ready = Gauge(
            "veltrix_model_ready", "1 if the model is loaded.", ["model", "required"], registry=r
        )
        self.model_info = Gauge(
            "veltrix_model_info", "Served version; always 1.", ["model", "version"], registry=r
        )
        self.forecast = Gauge(
            "veltrix_forecast_flow_m3h",
            "Most recent forecast returned.",
            ["zone", "horizon_h"],
            registry=r,
        )
        self.leak_checks = Counter(
            "veltrix_leak_checks", "Leak checks by result.", ["zone", "alarm"], registry=r
        )
        self.leak_score = Gauge(
            "veltrix_leak_score", "Most recent leak score.", ["zone"], registry=r
        )
        self.pump_checks = Counter(
            "veltrix_pump_risk_checks", "Pump risk checks by result.", ["alert"], registry=r
        )
        self.missing = Histogram(
            "veltrix_input_missing_ratio",
            "Share of missing hours in accepted requests.",
            ["route"],
            buckets=MISSING_BUCKETS,
            registry=r,
        )
        self._zones: set[str] = set()

    def set_models(self, store: ModelStore, zones: set[str]) -> None:
        self._zones = zones
        for key, m in store.models.items():
            self.model_ready.labels(key, str(m.entry.required).lower()).set(m.ready)
            if m.ready:
                self.model_info.labels(key, m.version).set(1)

        # Start at 0 instead of absent: rate() misses the first alarm of a series
        # that did not exist before it.
        for z in zones:
            for alarm in ("true", "false"):
                self.leak_checks.labels(z, alarm)

    def zone(self, zone: str) -> str:
        return zone if zone in self._zones else OTHER

    def observe_missing(self, route: str, values: list[float | None]) -> None:
        self.missing.labels(route).observe(sum(v is None for v in values) / len(values))

    def render(self) -> bytes:
        return generate_latest(self.registry)
