"""Restored composite identities must agree with the visible 3D selector."""

import json

import pytest
from test_model3d_sources import result
from test_model3d_workspace import workspace as workspace_base  # noqa: F401

from cervical_imu_lab.ui.model3d_review import same_editable_revision


@pytest.fixture
def revision_workspace(workspace_base):  # noqa: F811
    w = workspace_base
    older = result("f2919255-1a9c-42b5-832c-65a63119600e", "forward_only", "2026-09-23T04:23:55Z")
    newer = result("589782c7-0ee3-416f-a231-3b00e1b63fd8", "forward_only", "2026-09-27T08:59:44Z")
    w.video._tapnext_mode_history = {"forward_only": [older, newer]}
    w.video._tracking_result = newer
    w.refresh_sources()
    return w


def saved_older_state(w):
    w.revision_combo.setCurrentIndex(1)
    # JSON reconstructs equal identity values as distinct Python objects.
    state = json.loads(json.dumps(w.session_state()))
    w.revision_combo.setCurrentIndex(0)
    return state


def test_restored_selector_and_refresh_match_the_saved_revision(revision_workspace):
    w = revision_workspace
    state = saved_older_state(w)
    w.restore_state(state)
    for _ in range(2):
        expected = (state["tracking_sha256"], state["tracking_revision_id"])
        assert tuple(w.revision_combo.currentData()) == expected
        assert (w._selected_hash, w._selected_revision) == expected
        assert "2026-09-23" in w.revision_combo.currentText()
        w.refresh_sources()


def test_busy_selector_restores_visible_selection_without_changing_source(revision_workspace):
    w = revision_workspace
    state = saved_older_state(w)
    w.restore_state(state)
    w.video._active_model3d_worker = object()
    try:
        w.revision_combo.setCurrentIndex(0)
        expected = (state["tracking_sha256"], state["tracking_revision_id"])
        assert tuple(w.revision_combo.currentData()) == expected
        assert (w._selected_hash, w._selected_revision) == expected
    finally:
        w.video._active_model3d_worker = None


def test_matching_video_requires_an_explicit_revision_choice(revision_workspace):
    w = revision_workspace
    w.restore_state(saved_older_state(w))
    assert not same_editable_revision(w)
    w.revision_combo.setCurrentIndex(0)
    assert same_editable_revision(w)
    assert tuple(w.revision_combo.currentData()) == (w._selected_hash, w._selected_revision)
