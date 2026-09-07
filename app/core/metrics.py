"""Prometheus metrics.

Structured logs answer "what happened to this request"; they are a poor way to
answer "is the API slow right now" or "how many documents failed today", which
needs an aggregate over time rather than a search.  These are the few series
that would actually be alerted on:

* request rate, error rate and latency, by route — the golden signals
* OCR outcomes and duration — the slowest, most failure-prone path in the system
* queue depth — the number that says whether workers are keeping up

Everything is optional: without ``prometheus-client`` installed the module
degrades to no-ops and ``/metrics`` reports that it is unavailable, so the
dependency stays out of a minimal deployment.

Route labels use the *template* (``/api/v1/invoices/{invoice_id}``), never the
resolved path — one series per route, not one per invoice id.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

try:
    from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

    AVAILABLE = True
except ImportError:  # pragma: no cover - exercised by not installing the package
    AVAILABLE = False
    CONTENT_TYPE_LATEST = "text/plain"

if AVAILABLE:
    REQUESTS = Counter(
        "einvoice_http_requests_total",
        "HTTP requests handled.",
        ["method", "route", "status"],
    )
    REQUEST_SECONDS = Histogram(
        "einvoice_http_request_duration_seconds",
        "Time to handle a request.",
        ["method", "route"],
        # Tuned for this API: most calls are single-digit milliseconds, and the
        # tail that matters is a slow database query, not OCR (which is not
        # served in-request any more).
        buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
    )
    OCR_JOBS = Counter(
        "einvoice_ocr_jobs_total",
        "OCR jobs by outcome.",
        ["outcome"],  # processed | failed | missing
    )
    OCR_SECONDS = Histogram(
        "einvoice_ocr_duration_seconds",
        "Time to OCR one document, end to end.",
        # Whole seconds to minutes: a page takes ~40s on the default profile.
        buckets=(5, 10, 20, 30, 45, 60, 120, 300, 600, 1800),
    )
    OCR_IN_FLIGHT = Gauge(
        "einvoice_ocr_jobs_in_flight",
        "OCR jobs running in this process right now.",
    )


def observe_request(method: str, route: str, status: int, seconds: float) -> None:
    """Records one handled request."""
    if not AVAILABLE:
        return
    REQUESTS.labels(method=method, route=route, status=str(status)).inc()
    REQUEST_SECONDS.labels(method=method, route=route).observe(seconds)


def observe_ocr(outcome: str, seconds: float) -> None:
    """Records one finished OCR job."""
    if not AVAILABLE:
        return
    OCR_JOBS.labels(outcome=outcome).inc()
    OCR_SECONDS.observe(seconds)


def ocr_started() -> None:
    if AVAILABLE:
        OCR_IN_FLIGHT.inc()


def ocr_finished() -> None:
    if AVAILABLE:
        OCR_IN_FLIGHT.dec()


def render() -> tuple[bytes, str]:
    """The current metrics in Prometheus exposition format."""
    if not AVAILABLE:
        return (
            b"# prometheus-client is not installed; metrics are disabled.\n",
            "text/plain; charset=utf-8",
        )
    return generate_latest(), CONTENT_TYPE_LATEST


def route_template(scope: Any) -> str:
    """The matched route pattern, or a safe placeholder.

    Labelling by raw path would create a new time series per invoice id, which
    is how a metrics backend gets taken down by its own client.

    Since Starlette 1.0 an included router stays nested, so the matched route's
    own ``path`` is relative to its router (``/invoices/{invoice_id}``) and no
    scope key carries the full template. It is rebuilt here: the leaf template
    with its parameters substituted is the tail of the concrete request path,
    and whatever precedes that tail is the router prefix.
    """
    route = scope.get("route")
    template = getattr(route, "path_format", None) or getattr(route, "path", None)
    if not template:
        # Unmatched paths (404s, probes) collapse into one series rather than
        # one per URL somebody happened to request.
        return "unmatched"
    template = str(template)

    concrete_tail = template
    for name, value in (scope.get("path_params") or {}).items():
        concrete_tail = concrete_tail.replace("{" + name + "}", str(value))
    request_path = str(scope.get("path") or "")
    if request_path.endswith(concrete_tail):
        return request_path[: len(request_path) - len(concrete_tail)] + template
    return template
