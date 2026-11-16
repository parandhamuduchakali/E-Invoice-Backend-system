"""Explicit, metadata-only Logfire telemetry. No standard-log or payload export.

Logging handlers/automatic FastAPI instrumentation would collect reset emails,
validation inputs and document contents. This module sends an allowlist instead.
Failures are deliberately isolated from the application, and tests opt out.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

logger = logging.getLogger(__name__)
_client: Any = None
_delivery = {"accepted": 0, "rejected": 0}
_SAFE_AUTH_ROUTES = {
    prefix + "/" + name
    for prefix in ("/auth", "/api/v1/auth")
    for name in (
        "register",
        "login",
        "logout",
        "refresh",
        "forgot-password",
        "reset-password",
        "me",
    )
}


def scrub_match(match: Any) -> Any:
    """Preserve only code-authored labels that default scrubbing over-redacts."""
    if (
        match.path == ("attributes", "route")
        and isinstance(match.value, str)
        and match.value in _SAFE_AUTH_ROUTES
    ):
        return match.value
    if match.path == ("attributes", "case") and match.value in ("test_auth", "test_password_reset"):
        return match.value
    if match.path == ("attributes", "suite") and match.value == "auth-api-regression":
        return match.value
    return None


def configure(settings: Any) -> bool:
    """Configure a private SDK instance only when explicitly enabled with a token."""
    global _client
    if not settings.logfire_enabled:
        return False
    if _client is not None:
        return True
    if not settings.logfire_token.get_secret_value():
        logger.warning("Logfire enabled without a token; telemetry disabled.")
        return False
    try:
        import logfire

        _client = logfire.configure(
            local=True,
            send_to_logfire=True,
            token=settings.logfire_token.get_secret_value(),
            service_name=settings.logfire_service_name,
            service_version=settings.app_version,
            environment=settings.environment,
            console=False,
            metrics=False,
            inspect_arguments=False,
            add_baggage_to_attributes=False,
            distributed_tracing=False,
            fleet=False,
            scrubbing=logfire.ScrubbingOptions(callback=scrub_match),
            advanced=logfire.AdvancedOptions(server_response_hook=_response),
        )
    except Exception:
        # Provider exceptions may include credentials. Log only a fixed message.
        logger.warning("Logfire could not initialize; API operation is unaffected.")
        _client = None
    return _client is not None


def _response(response: Any) -> None:
    """Ingestion acknowledgement counts only; never read a provider response body."""
    try:
        response = response.response
        if response.request.path_url.split("?", 1)[0] not in ("/v1/traces", "/v1/logs"):
            return
        _delivery["accepted" if 200 <= response.status_code < 300 else "rejected"] += 1
    except Exception:
        logger.debug("Logfire acknowledgement could not be counted.")


def delivery_status() -> dict[str, int]:
    return dict(_delivery)


def start_request(method: str) -> Any:
    if _client is None:
        return None
    try:
        # Only standard method names are allowed; the method is client input too.
        safe_method = (
            method
            if method in {"GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"}
            else "OTHER"
        )
        span = _client.span("API {method}", method=safe_method)
        span.__enter__()
        return span
    except Exception:
        return None


def finish_request(span: Any, scope: Any, status: int, duration_ms: float) -> None:
    if span is None:
        return
    try:
        # Only the route object authored in code, never raw URLs, query values,
        # caller-supplied request IDs, cookies, headers, request or response data.
        route = scope.get("route")
        template = (
            getattr(route, "path_format", None) or getattr(route, "path", None) or "unmatched"
        )
        span.set_attributes(
            {
                "route": template,
                "status_code": int(status),
                "duration_ms": round(duration_ms, 2),
                "failed": status >= 400,
            }
        )
    except Exception:
        logger.debug("Logfire request metadata could not be attached.")
    finally:
        try:
            # No exception object/stack/locals enter the SDK, even on HTTP 500.
            span.__exit__(None, None, None)
        except Exception:
            logger.debug("Logfire request span could not be closed.")


def record_evaluation(suite: str, results: Sequence[dict[str, Any]]) -> None:
    """Send only names authored in code and numeric/boolean evaluation results."""
    if _client is None:
        return
    try:
        with _client.span("Evaluation {suite}", suite=suite, case_count=len(results)):
            for result in results:
                _client.info(
                    "Evaluation case {case}",
                    case=result["case"],
                    passed=bool(result["passed"]),
                    score=float(result["score"]),
                    duration_ms=float(result.get("duration_ms", 0)),
                )
    except Exception:
        logger.warning("Evaluation telemetry could not be emitted; local results remain available.")


def flush() -> bool:
    if _client is None:
        return False
    try:
        return bool(_client.force_flush(timeout_millis=5000))
    except Exception:
        return False
