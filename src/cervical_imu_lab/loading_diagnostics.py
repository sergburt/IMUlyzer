"""Opt-in process-local loading timings; no scientific values or frame locals logged."""

from __future__ import annotations

import atexit
import json
import os
import sys
import tempfile
import threading
import traceback
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter, process_time

_trace = None
_observer = ContextVar("loading_stage_observer", default=None)


def _working_set_mb(*, peak=False):
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t)
                for name in (
                    "peak",
                    "working_set",
                    "peak_paged",
                    "paged",
                    "peak_nonpaged",
                    "nonpaged",
                    "pagefile",
                    "peak_pagefile",
                )
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        if ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.c_void_p(-1), ctypes.byref(counters), counters.cb):
            value = counters.peak if peak else counters.working_set
            return round(value / 1024**2, 1)
    except Exception:
        pass
    return None


class LoadingTrace:
    def __init__(self, path, *, interval_s=10.0):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Store Python redirects AppData; Explorer needs the physical directory.
        self.path = self.path.parent.resolve() / self.path.name
        self.stream = self.path.open("x", encoding="utf-8", buffering=1)
        self.started = perf_counter()
        self.cpu_started = process_time()
        self.lock = threading.RLock()
        self.active = {}
        self.sequence = 0
        self.stopped = threading.Event()
        self.interval_s = interval_s
        self.emit("log_started", "Application startup", pid=os.getpid(), python=sys.version.split()[0])
        self.worker = threading.Thread(target=self._watch, name="loading-diagnostics", daemon=True)
        try:
            self.worker.start()
        except RuntimeError:
            self.emit("watchdog_unavailable", "Periodic stack sampling could not start")

    def emit(self, event, stage, **details):
        with self.lock:
            if self.stopped.is_set():
                return
            try:
                row = {
                    "timestamp_utc": datetime.now(UTC).isoformat(timespec="milliseconds"),
                    "elapsed_s": round(perf_counter() - self.started, 3),
                    "cpu_s": round(process_time() - self.cpu_started, 3),
                    "working_set_mb": _working_set_mb(),
                    "peak_working_set_mb": _working_set_mb(peak=True),
                    "thread": threading.current_thread().name,
                    "event": event,
                    "stage": stage,
                    **details,
                }
                self.stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                self.stream.flush()  # Preserve the last reached stage on an interrupted load.
            except Exception:
                # Logging is never permitted to prevent opening scientific evidence.
                pass

    @contextmanager
    def stage(self, label):
        start = perf_counter()
        thread_id = threading.get_ident()
        with self.lock:
            self.sequence += 1
            identity = self.sequence
            parent = next(
                (key for key, item in reversed(tuple(self.active.items())) if item[0] == thread_id), None
            )
            self.active[identity] = (thread_id, label, start)
        self.emit("begin", label, stage_id=identity, parent_id=parent)
        status, error = "completed", None
        try:
            yield
        except BaseException as exc:
            status, error = "failed", type(exc).__name__
            raise
        finally:
            with self.lock:
                self.active.pop(identity, None)
            self.emit(
                "end",
                label,
                stage_id=identity,
                status=status,
                duration_s=round(perf_counter() - start, 3),
                error_type=error,
            )

    def sample(self):
        """Sample only active loading spans. Stack locations, never locals/data."""
        with self.lock:
            active = tuple(self.active.items())
        if not active:
            return
        now = perf_counter()
        frames = sys._current_frames()
        threads = {thread.ident: thread.name for thread in threading.enumerate()}
        try:
            stacks = {}
            for thread_id in {item[0] for _, item in active}:
                frame = frames.get(thread_id)
                if frame is not None:
                    stacks[threads.get(thread_id, str(thread_id))] = [
                        {"file": item.filename, "line": item.lineno, "function": item.name}
                        for item in traceback.extract_stack(frame, limit=24)
                    ]
            self.emit(
                "still_loading",
                "Active loading stages",
                active=[
                    {"stage_id": identity, "stage": label, "duration_s": round(now - start, 3)}
                    for identity, (_, label, start) in active
                ],
                stacks=stacks,
            )
        finally:
            del frames  # Do not retain references into live application frames.

    def _watch(self):
        while not self.stopped.wait(self.interval_s):
            try:
                self.sample()
            except Exception:
                pass

    def close(self):
        with self.lock:
            if self.stopped.is_set():
                return
            self.emit("log_closed", "Application exit")
            self.stopped.set()
            try:
                self.stream.close()
            except OSError:
                pass


def start_loading_log(directory=None):
    """One unique log per launch, outside the repository and session evidence."""
    global _trace
    if _trace is not None:
        return _trace.path
    roots = (
        [Path(directory)]
        if directory is not None
        else [
            Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "CervicalIMULab" / "logs",
            Path(tempfile.gettempdir()) / "CervicalIMULab" / "logs",
        ]
    )
    name = f"loading-{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}-{os.getpid()}.jsonl"
    for root in roots:
        try:
            _trace = LoadingTrace(root / name)
        except (OSError, ValueError):
            continue
        atexit.register(_trace.close)
        try:
            if sys.stderr is not None:
                print(f"Loading log: {_trace.path}", file=sys.stderr)
        except (OSError, ValueError):
            pass
        return _trace.path
    return None


def loading_log_path():
    return None if _trace is None else _trace.path


def loading_event(label, **details):
    if _trace is not None:
        _trace.emit("milestone", label, **details)


@contextmanager
def loading_observer(callback):
    """Worker-safe stage/cancellation observer; callbacks must not access Qt."""
    token = _observer.set(callback)
    try:
        yield
    finally:
        _observer.reset(token)


@contextmanager
def loading_stage(label, *, nested_only=False, observe=True):
    observer = _observer.get() if observe else None
    if observer is not None:
        observer(label)
    if _trace is None or (nested_only and not _trace.active):
        yield
    else:
        with _trace.stage(label):
            yield


def loading_call(label, function, *args, **kwargs):
    with loading_stage(label):
        return function(*args, **kwargs)
