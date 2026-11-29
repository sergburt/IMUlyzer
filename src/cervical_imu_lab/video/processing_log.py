"""Append-only, best-effort wall-clock diagnostics; never measurement evidence."""

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps
import json
import logging
from collections import defaultdict
import os
from pathlib import Path
from time import perf_counter
from uuid import uuid4

CURRENT = ContextVar("video_processing_log", default=None)
ENV_DIRECTORY = "CERVICAL_IMU_PROCESSING_LOG_DIR"


def log_root():
    from .backends.neural_protocol import default_runtime_root
    return Path(os.environ.get("CERVICAL_IMU_PROCESSING_LOG_ROOT") or
                default_runtime_root().parent / "processing_logs")


class ProcessingLog:
    def __init__(self, directory, role):
        self.directory = Path(directory)
        self.path = self.directory / f"{role}-{os.getpid()}-{uuid4().hex[:8]}.jsonl"
        self.started = perf_counter()
        self.stack = []
        self.disabled = False

    @classmethod
    def create(cls, **details):
        directory = log_root() / (datetime.now().strftime("%Y%m%d-%H%M%S-%f-") + uuid4().hex[:12])
        log = cls(directory, "application")
        log.event("attempt", "start", **details)
        return log

    def event(self, stage, event="info", **details):
        if self.disabled:
            return
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            row = {"schema": "cervical_imu_lab.processing_timing.v1",
                   "utc": datetime.now(timezone.utc).isoformat(), "pid": os.getpid(),
                   "process_elapsed_s": perf_counter() - self.started,
                   "active_span": self.stack[-1] if self.stack else None,
                   "stage": stage, "event": event, **details}
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        except (OSError, TypeError, ValueError):
            self.disabled = True
            logging.getLogger(__name__).warning("Processing timing log unavailable: %s", self.path)

    @contextmanager
    def span(self, stage, **details):
        identity = uuid4().hex[:12]
        parent = self.stack[-1] if self.stack else None
        self.event(stage, "start", span=identity, parent=parent, **details)
        self.stack.append(identity)
        started = perf_counter()
        status = "complete"
        error = None
        try:
            yield
        except BaseException as exc:
            status, error = "failed", str(exc)
            raise
        finally:
            self.stack.pop()
            self.event(stage, "end", span=identity, parent=parent,
                       elapsed_s=perf_counter() - started, status=status, error=error, **details)


@contextmanager
def measure(stage, **details):
    log = CURRENT.get()
    if log is None:
        yield
    else:
        with log.span(stage, **details):
            yield


def event(stage, kind="info", **details):
    log = CURRENT.get()
    if log is not None:
        log.event(stage, kind, **details)


def timed(stage):
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            with measure(stage):
                return function(*args, **kwargs)
        return wrapped
    return decorate


def read_events(directory):
    rows = []
    for path in sorted(Path(directory).glob("*.jsonl")):
        try:
            with path.open(encoding="utf-8") as stream:
                for line in stream:
                    try:
                        row = json.loads(line)
                        if isinstance(row, dict):
                            rows.append(row)
                    except ValueError:
                        pass  # A concurrently written/incomplete final row is not evidence.
        except OSError:
            continue
    return sorted(rows, key=lambda row: row.get("utc", ""))


def report(directory):
    rows = read_events(directory)
    lines = [f"Processing log: {directory}",
             "Wall-clock seconds. Nested stages overlap: do not add parent and child totals.",
             "Model-call time includes input preparation, CPU/GPU work and output transfer; not GPU-only time.", ""]
    totals = defaultdict(lambda: [0, 0.])
    for row in rows:
        if row.get("event") == "end" and row.get("status") == "complete":
            totals[row["stage"]][0] += 1
            totals[row["stage"]][1] += row.get("elapsed_s", 0.)
    lines.append("Completed stage totals (inclusive, not additive across levels):")
    for stage, (count, elapsed) in sorted(totals.items(), key=lambda item: -item[1][1]):
        lines.append(f"{elapsed:9.3f} s  {count:4d} calls  {stage}")
    lines.append("\nRecent events (full history retained in JSONL files):")
    for row in rows[-300:]:
        stage, kind = row.get("stage"), row.get("event")
        if kind == "end":
            detail = " ".join(f"{key}={row[key]}" for key in
                              ("holder", "direction", "pass_index", "frames", "first_frame", "last_frame")
                              if key in row)
            lines.append(f"{row.get('elapsed_s', 0):9.3f} s  {stage}  {row.get('status', '')} {detail}")
        elif kind == "start":
            lines.append(f"Started: {stage} " + " ".join(f"{k}={row[k]}" for k in
                         ("backend", "holder", "direction", "frames", "pass_index") if k in row))
        else:
            details = {k: v for k, v in row.items() if k not in
                       {"schema", "utc", "pid", "process_elapsed_s", "stage", "event"}}
            lines.append(f"{stage} · {kind}: {json.dumps(details, ensure_ascii=False)}")
    return "\n".join(lines)
