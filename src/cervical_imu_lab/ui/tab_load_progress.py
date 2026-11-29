"""Thread-safe tab progress and advisory timings, separate from session evidence."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from statistics import median
from threading import Lock
from time import monotonic

TIMING_VERSION = "bounded-native-json-v1"


def timing_key(payload, group, catalogue, shared_ready):
    """Exact saved workload + warm/cold state; no paths/data stored in the timing file."""
    try:
        inputs = {
            "version": TIMING_VERSION,
            "group": group,
            "payload": payload,
            "runs": [(key, entry.artifact_sha256, catalogue.state(key))
                     for key, entry in sorted(catalogue.descriptors.items())],
            "shared_ready": shared_ready,
        }
        return hashlib.sha256(json.dumps(inputs, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    except (AttributeError, TypeError, ValueError):
        return None  # Estimation is optional; it must never prevent a load.


def duration_text(seconds):
    seconds = max(0, int(seconds))
    return f"{seconds // 60} min {seconds % 60:02d} s" if seconds >= 60 else f"{seconds} s"


class TimingHistory:
    def __init__(self, path=None):
        self.path = Path(path) if path is not None else None
        self.rows = {}
        if self.path is not None:
            try:
                if self.path.stat().st_size <= 128 * 1024:
                    value = json.loads(self.path.read_text(encoding="utf-8"))
                    if value.get("version") == TIMING_VERSION:
                        for key, samples in value["rows"].items():
                            if (len(key) == 64 and len(samples) <= 5 and all(
                                type(x) in (int, float) and math.isfinite(x) and x > 0 for x in samples
                            )):
                                self.rows[key] = samples
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                self.rows = {}

    def range(self, key):
        samples = self.rows.get(key, ())
        if not samples:
            return None
        middle = median(samples)
        return min(min(samples), middle * .75), max(max(samples), middle * 1.5)

    def record(self, key, seconds):
        if key is None or not math.isfinite(seconds) or seconds <= 0:
            return
        self.rows[key] = [*self.rows.pop(key, []), round(seconds, 3)][-5:]
        self.rows = dict(list(self.rows.items())[-256:])
        if self.path is None:
            return
        temporary = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent,
                                             prefix="tab-load-", suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
                json.dump({"version": TIMING_VERSION, "rows": self.rows}, stream, separators=(",", ":"))
            os.replace(temporary, self.path)
        except OSError:
            pass  # Diagnostic failure cannot fail scientific loading.
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    pass


class TabLoadProgress:
    def __init__(self, *, now=monotonic):
        self.now = now
        self.requested = now()
        self.started = None
        self.install_started = None
        self.stage = "Queued behind another saved view"
        self.lock = Lock()

    def begin(self):
        with self.lock:
            self.started = self.now()
            self.stage = "Preparing exact saved inputs"

    def observe(self, stage):
        with self.lock:
            self.stage = stage

    def installing(self):
        with self.lock:
            self.install_started = self.now()
            self.stage = "Installing prepared view"

    def snapshot(self):
        with self.lock:
            now = self.now()
            return {
                "stage": self.stage,
                "queued": self.started is None,
                "elapsed": now - self.requested,
                "queue_seconds": (now if self.started is None else self.started) - self.requested,
                "active_seconds": 0 if self.started is None else now - self.started,
                "install_seconds": 0 if self.install_started is None else now - self.install_started,
            }

    def label(self, group, estimate=None, *, cancelling=False):
        row = self.snapshot()
        state = "Queued" if row["queued"] else "Loading"
        if cancelling:
            state = "Cancelling at the next safe checkpoint"
        if row["queued"]:
            remaining = "Remaining: waiting for the current load; estimate unavailable"
        elif estimate is None:
            remaining = "Remaining: estimating — no matching completed load yet"
        elif row["active_seconds"] >= estimate[1]:
            remaining = "Remaining: longer than previous loads; estimate unavailable"
        else:
            low, high = (max(1, bound - row["active_seconds"]) for bound in estimate)
            remaining = f"Estimated remaining: about {duration_text(low)}–{duration_text(high)}"
        return (
            f"{state} · {group}\nLatest stage: {row['stage']}\n"
            f"Elapsed: {duration_text(row['elapsed'])} · Waiting: {duration_text(row['queue_seconds'])}\n"
            f"{remaining}\nOther tabs and saved history remain available."
        )
