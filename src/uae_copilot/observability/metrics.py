"""Prometheus-style metrics exposition backed by the query log.

Keeps a couple of in-process counters (requests, errors) and derives the rest
from the `query_log` aggregate so `/metrics` reflects real usage.
"""

from __future__ import annotations

from threading import Lock

_lock = Lock()
_counters: dict[str, float] = {"requests_total": 0.0, "errors_total": 0.0}


def incr(name: str, amount: float = 1.0) -> None:
    with _lock:
        _counters[name] = _counters.get(name, 0.0) + amount


def render_metrics() -> str:
    """Render Prometheus exposition text from counters + query-log stats."""
    from .. import db

    lines: list[str] = []

    def metric(name: str, value: float, help_text: str, mtype: str = "gauge") -> None:
        lines.append(f"# HELP {name} {help_text}")
        lines.append(f"# TYPE {name} {mtype}")
        lines.append(f"{name} {value}")

    with _lock:
        req = _counters.get("requests_total", 0.0)
        err = _counters.get("errors_total", 0.0)
    metric("uae_copilot_requests_total", req, "Total /ask requests served", "counter")
    metric("uae_copilot_errors_total", err, "Total request errors", "counter")

    try:
        stats = db.query_log_stats()
        metric("uae_copilot_queries_logged_total", stats["total_queries"], "Queries in the log", "counter")
        metric("uae_copilot_avg_latency_ms", stats["avg_latency_ms"], "Average total latency (ms)")
        metric("uae_copilot_avg_cost_usd", stats["avg_cost_usd"], "Average cost per query (USD)")
        metric("uae_copilot_low_confidence_rate", stats["low_confidence_rate"], "Low-confidence answer rate")
        metric("uae_copilot_refusal_rate", stats["refusal_rate"], "Not-covered (refusal) rate")
    except Exception:
        # Metrics must not fail if the DB is unavailable.
        pass

    return "\n".join(lines) + "\n"
