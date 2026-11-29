"""Completed numerical evidence survives failures installing its UI projections."""
# ruff: noqa: F811

from dataclasses import replace

import pytest
from test_session_bindings import result, windows  # noqa: F401

from cervical_imu_lab.persistence.session_history import load_session_graph
from cervical_imu_lab.services import RunMode
from cervical_imu_lab.ui.session_bindings import capture_workspace, restore_workspace
from cervical_imu_lab.ui.session_widget_state import blocked_tree


@pytest.mark.parametrize("owner,method", [
    ("project_tab", "set_result"),
    ("calibration_tab", "set_result"),
    ("algorithm_tab", "set_result"),
    ("analysis_workspace", "register_processing_result"),
    ("analysis_workspace", "select_result"),
    ("runs_tab", "set_runs"),
    ("algorithm_tab", "set_runs"),
])
def test_completed_run_survives_view_failure(windows, result, tmp_path, monkeypatch, owner, method):
    window = windows()
    window._session_restoring = False
    auto_saves = []
    monkeypatch.setattr(window.sessions, "_save_completed", lambda: auto_saves.append(True))
    committed, displayed = [], []
    window.runCommitted.connect(committed.append)
    window.resultDisplayed.connect(displayed.append)
    assert not window.sessions._pending_auto

    def fail(*_args, **_kwargs):
        # Membership must exist before ANY view can fail or dispatch events.
        assert window.ledger.get(result.run_id) is result
        raise RuntimeError("injected view failure")

    monkeypatch.setattr(getattr(window, owner), method, fail)
    window._job_result(result.generation_id, result)
    assert committed == [result]
    assert displayed == []
    assert window.current_result is result
    assert window._session_all_runs[result.run_id] is result
    assert window.sessions._pending_auto or auto_saves
    assert "view update failed" in window.algorithm_tab.processing_errors.text()
    assert "injected view failure" in window._last_error_details

    root = tmp_path / "captured"
    payload = capture_workspace(window, root)
    graph = load_session_graph(root / payload["result_graph"])
    assert result.run_id in graph["ledger_ids"]
    assert graph["current_id"] == result.run_id
    assert graph["runs"].resolve(result.run_id).mode is RunMode.COMMITTED

    if owner == "analysis_workspace" and method == "register_processing_result":
        reopened = windows()
        with blocked_tree(reopened):
            restore_workspace(reopened, payload, root)
        reopened.chrome.selector.refresh()
        assert any((reopened.chrome.selector.itemData(i) or {}).get("id") == result.run_id
                   for i in range(reopened.chrome.selector.count()))


@pytest.mark.parametrize("mode", [RunMode.COMMITTED, RunMode.PREVIEW])
def test_capture_recovers_only_completed_current_run(windows, result, tmp_path, mode):
    window = windows()
    current = replace(result, mode=mode)
    unrelated = replace(result, run_id="unrelated-retained-evidence")
    window.current_result = current
    window._session_all_runs[unrelated.run_id] = unrelated
    root = tmp_path / "captured"
    payload = capture_workspace(window, root)
    graph = load_session_graph(root / payload["result_graph"])
    assert graph["ledger_ids"] == ([current.run_id] if mode is RunMode.COMMITTED else [])
    assert unrelated.run_id in graph["runs"]


def test_successful_commit_selects_exact_run_for_methods(windows, result, monkeypatch):
    window = windows()
    window._session_restoring = False
    monkeypatch.setattr(window.sessions, "_save_completed", lambda: None)
    window._job_result(result.generation_id, result)
    window.chrome.selector.refresh()
    assert window.analysis_workspace.result is result
    assert window.imu_comparison_tab.current_parent_source().run_id == result.run_id
    assert any((window.chrome.selector.itemData(i) or {}).get("id") == result.run_id
               for i in range(window.chrome.selector.count()))
    preview = replace(result, run_id="preview-only", mode=RunMode.PREVIEW)
    window._job_result(preview.generation_id, preview)
    assert window.ledger.get(preview.run_id) is None
    assert window.analysis_workspace.result is result
