"""Isolated dispatch diagnostic: no neural model or user session is run."""

from types import SimpleNamespace

from test_video_tapnext_workflow import tapnext_tab as _tapnext_tab

tapnext_tab = _tapnext_tab


def test_reviewed_tapnext_button_click_dispatch(tapnext_tab, monkeypatch):
    tab, edges = tapnext_tab
    lower, upper = edges["S3"]
    tab.canvas.set_edge("S3", lower + (7, 1), upper + (7, 1))
    tab.add_keyframe_button.click()
    assert tab.track_button.text() == "Retrack with corrections"
    dispatched = []
    original_pool = tab._pool
    monkeypatch.setattr(tab, "_pool", SimpleNamespace(start=dispatched.append))
    try:
        enabled = tab.track_button.isEnabled()
        tooltip = tab.track_button.toolTip()
        tab.track_button.click()
        print({"enabled": enabled, "dispatched": len(dispatched), "tooltip": tooltip,
               "status": tab.tracking_status.text()})
        assert enabled
        assert len(dispatched) == 1
        if dispatched:
            worker = dispatched[0]
            assert worker.backend_id == "tapnext"
            assert worker.processing_mode == "offline_full_sequence"
            assert worker.start_frame == 0
            assert tuple(edge.sensor_id for edge in worker.reviewed_keyframes[6]) == ("S3",)
    finally:
        tab._active_worker = None
        tab._pool = original_pool
