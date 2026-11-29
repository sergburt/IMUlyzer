"""Processing presentation changes do not alter scientific inputs or results."""
# ruff: noqa: F811 -- shared pytest fixtures

from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
from PySide6.QtWidgets import QPushButton
from test_model3d_sources import result, tab
from test_session_controller import window  # noqa: F401

from cervical_imu_lab.core_adapter import CorpusWorkbenchAdapter
from cervical_imu_lab.services.tracking_labels import BACKEND_LABELS, tracking_result_label
from cervical_imu_lab.ui.analysis_video_selection import dataset_label
from cervical_imu_lab.ui.model3d_sources import local_tracking_sources
from cervical_imu_lab.ui.parameter_panel import ParameterPanel
from cervical_imu_lab.ui.processing_setup import apply_state, capture_state


def test_all_advanced_groups_and_mixed_fields_are_visible(qtbot):
    specs = CorpusWorkbenchAdapter._parameter_specs()
    assert any(spec.advanced for spec in specs)
    panel = ParameterPanel(specs)
    qtbot.addWidget(panel)
    assert not hasattr(panel, "advanced_toggle")
    assert not any("advanced" in button.text().lower() for button in panel.findChildren(QPushButton))
    for spec in specs:
        assert not panel.groups[spec.group].isHidden()
        assert not panel._widgets[spec.key].isHidden()


def test_old_processing_draft_cannot_hide_advanced_settings(window):
    state = capture_state(window)
    legacy = deepcopy(state)
    legacy["views"]["advanced"] = False
    apply_state(window, legacy)
    restored = capture_state(window)
    assert restored["views"]["advanced"] is True
    assert restored["parameters"] == state["parameters"]
    assert not hasattr(window.algorithm_tab.parameter_panel, "advanced_toggle")


def test_next_run_note_hidden_but_timing_and_errors_preserved(window):
    video = window.algorithm_tab.video
    video.bind_trial_timing(lambda _: {"native_time_s": np.array([0., .1, .2])})
    video.set_trial("E1_1")
    video.segment_start.setValue(3.0)
    assert video.segment_end.value() == pytest.approx(3.2)
    assert video.alignment_status.isHidden()
    assert "Next RUN: end 3.200 s" in video.segment_start.toolTip()

    def unavailable(_):
        raise ValueError("Missing aligned source")

    video.bind_trial_timing(unavailable)
    assert not video.alignment_status.isHidden()
    assert "Missing aligned source" in video.alignment_status.text()
    assert "Next RUN" not in video.segment_start.toolTip()


@pytest.mark.parametrize("backend", BACKEND_LABELS)
@pytest.mark.parametrize("mode", ["forward_only", "forward_backward"])
def test_tracking_label_matches_analysis_and_3d_from_saved_backend(backend, mode):
    saved = replace(result(mode=mode), backend_id=backend)
    revision = saved.metadata["tracking_revision"]
    expected = tracking_result_label(backend, mode, revision)
    direction = "Forward-only" if mode == "forward_only" else "Forward/backward"
    assert expected == f"{BACKEND_LABELS[backend]} · {direction} · 2026-09-18 01:00:00 UTC"
    dataset = {"tracking": {"backend_id": backend, "metadata": saved.metadata}}
    assert dataset_label(dataset) == expected
    assert local_tracking_sources(tab(_tracking_result=saved))[0][1] == expected


def test_unrecognized_backend_and_missing_date_are_not_relabelled():
    assert tracking_result_label("custom-backend", "", {}) == "custom-backend · Date unknown"
    assert tracking_result_label("tapnext_base", "forward_only", {}).startswith("TAPNext · Forward-only")
    assert tracking_result_label("tapnext", "forward_only", {}).startswith("TAPNext++ · Forward-only")
