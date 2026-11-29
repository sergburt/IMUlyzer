"""Temporary, bounded display diagnostics; never scientific/session evidence."""

import json
import os
import traceback
from datetime import UTC, datetime
from functools import wraps
from pathlib import Path
from time import monotonic


class ContourDiagnostics:
    def __init__(self, repo_root):
        self.path = (Path(repo_root) / "local app" / "artifacts" / "contour_diagnostics"
                     / f"contours-{datetime.now(UTC):%Y%m%dT%H%M%S%fZ}-{os.getpid()}.log")
        self._last = {}
        self._bytes = 0
        self._failed = False

    def record(self, controller, target, frame, status, **details):
        # Diagnostic failures must never interrupt a redraw or session restore.
        try:
            if self._failed or self._bytes >= 2_000_000:
                return
            signature = json.dumps([status, details], sort_keys=True, default=str)
            now = monotonic()
            previous = self._last.get(target)
            if previous and previous[0] == signature and now - previous[1] < 2.0:
                return
            self._last[target] = (signature, now)
            w, v = controller.workspace, controller.video
            panel = controller.panel.state()
            from .model3d_sources import source_metadata

            try:
                active = v._analysis_tracking_result()
                identity = source_metadata(active) if active is not None else None
            except Exception as exc:
                identity = {"diagnostic_error": f"{type(exc).__name__}: {exc}"}
            row = {
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "target": target, "frame": frame, "status": status,
                "selected_tracking_sha256": getattr(w, "_selected_hash", None),
                "selected_revision": getattr(w, "_selected_revision", None),
                "selector_data": w.revision_combo.currentData(),
                "video_tracking": identity,
                "workspace_video_sha256": getattr(w, "_video_hash", None),
                "video_sha256": v._video_sha256,
                "mesh_loaded": controller._mesh is not None,
                "centre_loaded": controller._centre is not None,
                "reference": controller._reference,
                "projection": panel.get("projection_plane"),
                "panel_has_edge": panel.get("mapped_model_edge_mm") is not None,
                "panel_has_centre": panel.get("sensor_center_mm") is not None,
                "model_count": len(controller.models),
                "assignments": dict(controller.assignments),
                "details": details,
            }
            line = json.dumps(row, ensure_ascii=False, default=str) + "\n"
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(line)
            self._bytes += len(line.encode("utf-8"))
        except Exception:
            self._failed = True


def trace_contour_errors(function):
    """Observe unexpected exceptions without changing their existing behavior."""
    @wraps(function)
    def traced(self, *args, **kwargs):
        try:
            return function(self, *args, **kwargs)
        except Exception as exc:
            self._contour_diagnostics.record(
                self, function.__name__, args[0] if args else None, "unexpected_error",
                error_type=type(exc).__name__, error=str(exc),
                traceback=traceback.format_exc(limit=8),
            )
            raise
    return traced
