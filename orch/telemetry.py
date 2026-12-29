from __future__ import annotations

import importlib
import json
import os
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from orch import __version__


@dataclass
class SpanHandle:
    """Lightweight handle for setting safe scalar attributes on an active span."""

    name: str
    attributes: dict[str, Any] = field(default_factory=dict)
    _otel_span: Any | None = None

    def set_attribute(self, key: str, value: Any) -> None:
        safe = _safe_attribute_value(value)
        if safe is None:
            return
        self.attributes[key] = safe
        if self._otel_span is not None:
            try:
                self._otel_span.set_attribute(key, safe)
            except Exception:
                pass


def _safe_attribute_value(value: Any) -> str | int | float | bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value
    return str(value)[:256]


class TelemetryTracer:
    """Optional OpenTelemetry span emitter with zero-overhead no-op and local JSONL fallback."""

    def __init__(self, service_name: str = "orch-framework", *, jsonl_path: Path | None = None) -> None:
        self.service_name = service_name
        self._jsonl_path = jsonl_path
        self._write_lock = threading.Lock()
        self._otel_tracer: Any | None = self._load_otel_tracer(service_name)

    @staticmethod
    def otel_available() -> bool:
        try:
            importlib.import_module("opentelemetry.trace")
            return True
        except ImportError:
            return False

    @staticmethod
    def _load_otel_tracer(service_name: str) -> Any | None:
        try:
            otel_trace = importlib.import_module("opentelemetry.trace")
            return otel_trace.get_tracer(service_name, __version__)
        except Exception:
            return None

    def _effective_jsonl_path(self) -> Path | None:
        if self._jsonl_path is not None:
            return self._jsonl_path
        env_path = os.getenv("ORCH_OTEL_JSONL_PATH", "").strip()
        return Path(env_path).expanduser() if env_path else None

    @contextmanager
    def span(self, name: str, attributes: dict[str, Any] | None = None):
        start_wall = time.time()
        start_perf = time.perf_counter()
        safe_attrs = {
            k: v
            for k, raw in (attributes or {}).items()
            if (v := _safe_attribute_value(raw)) is not None
        }
        otel_cm = None
        otel_span = None
        if self._otel_tracer is not None:
            try:
                otel_cm = self._otel_tracer.start_as_current_span(name)
                otel_span = otel_cm.__enter__()
                for k, v in safe_attrs.items():
                    otel_span.set_attribute(k, v)
            except Exception:
                otel_cm = None
                otel_span = None

        handle = SpanHandle(name=name, attributes=dict(safe_attrs), _otel_span=otel_span)
        status = "ok"
        error_type = ""
        try:
            yield handle
        except BaseException as exc:
            status = "error"
            error_type = type(exc).__name__
            if otel_span is not None:
                try:
                    otel_span.record_exception(exc)
                except Exception:
                    pass
            raise
        finally:
            duration_ms = round((time.perf_counter() - start_perf) * 1000.0, 2)
            if otel_cm is not None:
                try:
                    otel_cm.__exit__(None, None, None)
                except Exception:
                    pass
            out_path = self._effective_jsonl_path()
            if out_path is not None:
                record = {
                    "service": self.service_name,
                    "version": __version__,
                    "name": name,
                    "ts": start_wall,
                    "duration_ms": duration_ms,
                    "status": status,
                    **({"error_type": error_type} if error_type else {}),
                    "attributes": handle.attributes,
                }
                try:
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    with self._write_lock, out_path.open("a", encoding="utf-8") as fp:
                        fp.write(json.dumps(record, ensure_ascii=False) + "\n")
                except OSError:
                    pass
