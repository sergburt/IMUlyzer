"""Real UI capture/reopen preserves history without resolving unvisited RUNs."""
# ruff: noqa: F811

from dataclasses import replace

import numpy as np
from test_session_bindings import result, windows  # noqa: F401

from cervical_imu_lab.persistence import session_history
from cervical_imu_lab.persistence.session_history import RunHistoryDescriptor, load_session_history
from cervical_imu_lab.ui.session_bindings import (
    PreparedWorkspace,
    _read_result_graph,
    capture_workspace,
    preflight_workspace,
    restore_workspace,
)
from cervical_imu_lab.ui.session_widget_state import blocked_tree


def test_capture_restore_recapture_preserves_unvisited_history(windows, result, tmp_path, monkeypatch):
    source = windows()
    historical = replace(result, run_id="unvisited-history")
    source.ledger.commit(historical)
    source.ledger.commit(result)
    source.current_result = result
    source.analysis_workspace.register_result(result, select=True)
    from cervical_imu_lab.ui.retired_workspace import RetiredWorkspace

    source._retired_workspace = RetiredWorkspace({}, {
        "publication_sources": [("Historical custom label", historical.run_id), ("Current", result.run_id)],
        "publication_current_id": result.run_id,
    }, tmp_path / "historical-artifacts")
    original_root = tmp_path / "original"
    payload = capture_workspace(source, original_root)
    original = load_session_history(original_root / payload["result_graph"])["runs"]
    previous_entry = original.descriptor(historical.run_id)
    previous_bytes = (original.root / previous_entry.artifact).read_bytes()
    decoded = []
    decoder = session_history.load_tracking_bundle

    def record_decode(*args, **kwargs):
        value = decoder(*args, **kwargs)
        if hasattr(value, "run_id"):
            decoded.append(value.run_id)
        return value

    monkeypatch.setattr(session_history, "load_tracking_bundle", record_decode)
    prepared = PreparedWorkspace()
    preflight_workspace(payload, original_root, prepared=prepared)
    prepared.verify_files()
    target = windows()
    with blocked_tree(target):
        restore_workspace(target, payload, original_root, prepared=prepared)
    assert historical.run_id not in decoded
    assert isinstance(target._session_run_catalogue.descriptor(historical.run_id), RunHistoryDescriptor)
    assert historical.run_id not in target._session_all_runs
    assert target.current_result.run_id == result.run_id
    assert target.analysis_workspace.result.run_id == result.run_id
    assert dict(target._retired_workspace.graph_state["publication_sources"])["Historical custom label"] == historical.run_id
    assert not hasattr(target, "stage14_tab")

    second_root = tmp_path / "second"
    second_payload = capture_workspace(target, second_root)
    reopened = load_session_history(second_root / second_payload["result_graph"])
    assert historical.run_id not in decoded
    assert set(reopened["ledger_ids"]) == {historical.run_id, result.run_id}
    assert ("Historical custom label", historical.run_id) in reopened["publication_sources"]
    catalogue = reopened["runs"]
    carried = catalogue.descriptor(historical.run_id)
    assert carried == previous_entry
    assert (catalogue.root / carried.artifact).read_bytes() == previous_bytes
    assert (original.root / previous_entry.artifact).read_bytes() == previous_bytes
    loaded = catalogue.resolve(historical.run_id)
    np.testing.assert_array_equal(loaded.positions, historical.positions)
    assert decoded.count(historical.run_id) == 1


def test_active_closure_loads_only_current_figure_and_video_binding(result, tmp_path):
    run_ids = ("current", "active-figure", "old-pinned-figure", "video")
    graph = {"runs": {key: replace(result, run_id=key) for key in run_ids},
             "current_id": "current", "ledger_ids": list(run_ids)}
    path = tmp_path / "history.json"
    session_history.save_session_history(graph, path)
    domain = {"consolidated_views": {"analysis": {"selected_run_id": "active-figure"}, "publication": {
        "selected_figure": "selected",
        "presets": {"selected": {"source_run_id": "old-pinned-figure"},
                    "other": {"source_run_id": "old-pinned-figure"}},
    }}}
    loaded = _read_result_graph(path, domain, {"imu_selection": {"run_id": "video"}})
    assert isinstance(loaded["runs"]["old-pinned-figure"], RunHistoryDescriptor)
    for key in ("current", "active-figure", "video"):
        assert not isinstance(loaded["runs"][key], RunHistoryDescriptor)
