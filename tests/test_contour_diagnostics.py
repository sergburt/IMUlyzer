import json
from dataclasses import replace

from test_model3d_alignment_integration import aligned_workspace  # noqa: F401
from test_model3d_shared_review import editable  # noqa: F401
from test_model3d_workspace import workspace as workspace_base  # noqa: F401


def rows(controller):
    return [json.loads(line) for line in controller._contour_diagnostics.path.read_text().splitlines()]


def test_contour_diagnostic_reports_success_and_revision_mismatch(editable):  # noqa: F811
    w = editable
    ctl = w.alignment_controller
    ctl.draw_video_contours(1)
    entry = rows(ctl)[-1]
    assert entry["status"] == "drawn"
    assert entry["details"]["canvas_holder_count"] > 0
    assert entry["video_tracking"]["revision_id"] == w.selected_revision_id()
    count = len(rows(ctl))
    ctl.draw_video_contours(1)
    assert len(rows(ctl)) == count  # Repeated playback state is rate-limited.
    w.video._tracking_result = replace(
        w.video._tracking_result, metadata={"tracking_revision": {"id": "other"}},
    )
    ctl.draw_video_contours(1)
    assert rows(ctl)[-1]["details"]["reason"] == "tracking_identity_mismatch"


def test_contour_diagnostic_records_hidden_render_error(editable, monkeypatch):  # noqa: F811
    from cervical_imu_lab.ui import model3d_alignment_controller as module

    ctl = editable.alignment_controller
    def fail(*args, **kwargs):
        raise ValueError("diagnostic test failure")
    monkeypatch.setattr(module, "planar_alignment_matrix", fail)
    ctl.draw_video_contours(1)
    entry = rows(ctl)[-1]
    assert entry["status"] == "render_error"
    assert entry["details"]["error"] == "diagnostic test failure"


def test_contour_diagnostic_write_failure_does_not_prevent_render(editable, tmp_path):  # noqa: F811
    ctl = editable.alignment_controller
    ctl._contour_diagnostics.path = tmp_path  # A directory cannot be opened as a log file.
    ctl._contour_diagnostics._last.clear()
    ctl.draw_video_contours(1)
    assert editable.video.canvas._model_contours
    assert ctl._contour_diagnostics._failed
