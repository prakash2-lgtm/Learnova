"""
Observability — structured ingress/egress logging for every agent in the mesh.

Every agent in the LangGraph mesh wraps its main entrypoint with
@log_agent_activity so the Observability Page has a uniform stream to render.

Logs are written as one JSON object per line to `agent_activity.log` (configurable
via LEARNOVAX_LOG_FILE). Each event has: timestamp, agent, direction (ingress/egress),
trace_id, engagement_id, payload, latency_ms (egress only), error (if any).
"""
from __future__ import annotations

import functools
import json
import logging
import os
import time
import traceback
import uuid
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, TypeVar

LOG_FILE = Path(os.getenv("LEARNOVAX_LOG_FILE", "agent_activity.log"))

# Trace + engagement context that flows through async/sync boundaries.
_trace_id: ContextVar[str | None] = ContextVar("trace_id", default=None)
_engagement_id: ContextVar[str | None] = ContextVar("engagement_id", default=None)

_logger = logging.getLogger("learnovax.agent_activity")
_logger.setLevel(logging.INFO)
_logger.propagate = False

if not _logger.handlers:
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(message)s"))
    _logger.addHandler(handler)


def set_context(*, engagement_id: str | None = None, trace_id: str | None = None) -> str:
    """Set per-request context. Returns the trace_id (generated if not given)."""
    tid = trace_id or uuid.uuid4().hex
    _trace_id.set(tid)
    if engagement_id is not None:
        _engagement_id.set(engagement_id)
    return tid


def _safe_payload(obj: Any, max_len: int = 4000) -> Any:
    """Best-effort JSON-safe coercion; truncate huge blobs so the log stays readable."""
    try:
        s = json.dumps(obj, default=str)
    except (TypeError, ValueError):
        s = str(obj)
    if len(s) > max_len:
        s = s[:max_len] + f"...<truncated {len(s) - max_len} chars>"
    try:
        return json.loads(s)
    except (TypeError, ValueError):
        return s


def _emit(event: dict) -> None:
    event["timestamp"] = datetime.now(timezone.utc).isoformat()
    event["trace_id"] = _trace_id.get()
    event["engagement_id"] = _engagement_id.get()
    _logger.info(json.dumps(event, default=str))


F = TypeVar("F", bound=Callable[..., Any])


def log_agent_activity(agent_name: str) -> Callable[[F], F]:
    """
    Decorator that logs ingress (args) and egress (return value or error)
    for an agent function. Works for both sync and async callables.
    """
    def decorator(fn: F) -> F:
        import inspect

        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def async_wrapper(*args, **kwargs):
                if _trace_id.get() is None:
                    set_context()
                _emit({
                    "agent": agent_name,
                    "direction": "ingress",
                    "payload": _safe_payload({"args": args[1:], "kwargs": kwargs}),
                })
                start = time.perf_counter()
                try:
                    result = await fn(*args, **kwargs)
                except Exception as e:
                    _emit({
                        "agent": agent_name,
                        "direction": "egress",
                        "error": f"{type(e).__name__}: {e}",
                        "traceback": traceback.format_exc(),
                        "latency_ms": round((time.perf_counter() - start) * 1000, 2),
                    })
                    raise
                _emit({
                    "agent": agent_name,
                    "direction": "egress",
                    "payload": _safe_payload(result),
                    "latency_ms": round((time.perf_counter() - start) * 1000, 2),
                })
                return result
            return async_wrapper  # type: ignore[return-value]

        @functools.wraps(fn)
        def sync_wrapper(*args, **kwargs):
            if _trace_id.get() is None:
                set_context()
            _emit({
                "agent": agent_name,
                "direction": "ingress",
                "payload": _safe_payload({"args": args[1:], "kwargs": kwargs}),
            })
            start = time.perf_counter()
            try:
                result = fn(*args, **kwargs)
            except Exception as e:
                _emit({
                    "agent": agent_name,
                    "direction": "egress",
                    "error": f"{type(e).__name__}: {e}",
                    "traceback": traceback.format_exc(),
                    "latency_ms": round((time.perf_counter() - start) * 1000, 2),
                })
                raise
            _emit({
                "agent": agent_name,
                "direction": "egress",
                "payload": _safe_payload(result),
                "latency_ms": round((time.perf_counter() - start) * 1000, 2),
            })
            return result
        return sync_wrapper  # type: ignore[return-value]
    return decorator
