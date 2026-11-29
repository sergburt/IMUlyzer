"""Metadata open is not numerical verification; unvisited evidence is retained."""

from threading import Event

import pytest
from test_session_history import _graph
from test_workspace_transaction import window  # noqa: F401

from cervical_imu_lab.persistence.session_history import (
    RunHistoryCatalogue,
    RunHistoryDescriptor,
    load_session_history,
    save_session_history,
)
from cervical_imu_lab.ui.deferred_workspace import metadata_preflight
from cervical_imu_lab.ui.deferred_workspace_restore import prepare_group
from cervical_imu_lab.ui.session_bindings import SCHEMA, PreparedWorkspace


def metadata_fixture(tmp_path):
    root = tmp_path / "snapshot"
    save_session_history(_graph(3), root / "workspace/history.json")
    payload = {
        "schema": SCHEMA,
        "settings": {},
        "domain": {},
        "result_graph": "workspace/history.json",
        "comparisons": [],
        "video": {"schema": "cervical_imu_lab.session_video.v1"},
    }
    return root, payload


def test_metadata_preflight_never_resolves_or_content_guards_runs(tmp_path, monkeypatch):
    root, payload = metadata_fixture(tmp_path)
    from cervical_imu_lab.services.session_verification import SessionVerificationCache

    def forbidden(*_args, **_kwargs):
        pytest.fail("metadata open entered a numerical verification path")

    monkeypatch.setattr(RunHistoryCatalogue, "resolve", forbidden)
    monkeypatch.setattr(SessionVerificationCache, "digest", forbidden)
    prepared = PreparedWorkspace()
    metadata_preflight(payload, root, prepared)
    assert prepared.metadata_only and prepared.ready
    assert len(prepared.graph["runs"]) == 3
    assert all(isinstance(value, RunHistoryDescriptor) for value in prepared.graph["runs"].values())
    catalogue = prepared.graph["_history_catalogue"]
    assert catalogue.verification == "fast"
    assert all(catalogue.state(identity) == "unloaded" for identity in catalogue)


def test_explicit_deep_verification_audits_saved_revision_without_approval(window, monkeypatch):  # noqa: F811
    from PySide6.QtWidgets import QMessageBox

    w, sessions = window, window.sessions
    run = _graph(1)["runs"]["RUN-0"]
    w.ledger.commit(run)
    w.current_result = run
    assert sessions.save()
    record = dict(sessions.record)
    import copy

    workflow = copy.deepcopy(sessions.workflow)
    _, directory, _ = sessions.store.load_snapshot(record["session_id"])
    before = {p: p.read_bytes() for p in directory.rglob("*") if p.is_file()}
    messages = []
    monkeypatch.setattr(QMessageBox, "information", lambda *args: messages.append(args[2]))
    sessions.deep_verify_saved_runs()
    assert messages and "1 RUN(s) checked" in messages[0]
    assert "approval is unchanged" in messages[0]
    assert sessions.record == record and sessions.workflow == workflow
    assert not sessions._loading
    assert all(p.read_bytes() == content for p, content in before.items())


def test_cancelled_group_preparation_does_not_resolve_any_source(tmp_path, monkeypatch):
    root, payload = metadata_fixture(tmp_path)
    prepared = PreparedWorkspace()
    metadata_preflight(payload, root, prepared)
    cancel = Event()
    cancel.set()
    monkeypatch.setattr(RunHistoryCatalogue, "resolve", lambda *_args: pytest.fail("cancelled read"))
    from concurrent.futures import CancelledError

    with pytest.raises(CancelledError):
        prepare_group(payload, root, prepared, "processing", cancel)


def test_unhydrated_save_preserves_exact_selection_and_run_artifacts(window, monkeypatch):  # noqa: F811
    w, sessions = window, window.sessions
    run = _graph(1)["runs"]["RUN-0"]
    w.ledger.commit(run)
    w.current_result = run
    w.analysis_workspace.register_result(run, select=True)
    assert sessions.save()
    identity = sessions.record["session_id"]
    before, root, _ = sessions.store.load_snapshot(identity)
    history = load_session_history(root / before["result_graph"], verify_all=False)
    originals = {
        value.artifact: (root / "workspace" / value.artifact).read_bytes()
        for value in history["runs"].descriptors.values()
    }
    assert sessions.open(identity)
    lazy = w._deferred_workspace
    assert lazy is not None and all(state == "unloaded" for state in lazy.states.values())
    assert w.algorithm_tab.geometry_controls.tracking_library._suspended
    assert w.current_result is None and w.analysis_workspace.result is None
    monkeypatch.setattr(RunHistoryCatalogue, "resolve", lambda *_args: pytest.fail("save decoded history"))
    assert sessions.save()
    after, new_root, _ = sessions.store.load_snapshot(identity)
    loaded = load_session_history(new_root / after["result_graph"], verify_all=False)
    assert loaded["current_id"] == "RUN-0"
    assert (
        after["domain"]["consolidated_views"]["analysis"]
        == before["domain"]["consolidated_views"]["analysis"]
    )
    for relative, content in originals.items():
        assert (new_root / "workspace" / relative).read_bytes() == content


def test_analysis_hydration_is_single_flight_and_does_not_restore_other_owners(window, qtbot):  # noqa: F811
    w, sessions = window, window.sessions
    run = _graph(1)["runs"]["RUN-0"]
    w.ledger.commit(run)
    w.current_result = run
    w.analysis_workspace.register_result(run, select=True)
    assert sessions.save()
    assert sessions.open(sessions.record["session_id"])
    lazy = w._deferred_workspace
    lazy.request("analysis")
    future = lazy._jobs["analysis"][0]
    lazy.request("analysis")
    assert lazy._jobs["analysis"][0] is future
    qtbot.waitUntil(lambda: not lazy.busy, timeout=30000)
    assert lazy.states["analysis"] == "ready", lazy.errors
    assert w.analysis_workspace.result.run_id == "RUN-0"
    assert w.current_result is None
    assert w.algorithm_tab.geometry_controls.tracking_library._suspended
    assert all(state == "unloaded" for group, state in lazy.states.items() if group != "analysis")
    assert sessions.save()
    assert sessions.open(sessions.record["session_id"])
    assert (
        w._deferred_workspace.payload["domain"]["consolidated_views"]["analysis"]["selected_run_id"]
        == "RUN-0"
    )


@pytest.mark.parametrize("visible", [True, False])
def test_processing_hydration_activates_overlay_only_when_visible(window, qtbot, monkeypatch, visible):  # noqa: F811
    from test_fast_session_contract import _saved_with_results

    w = window
    session_id, _, _, _, _ = _saved_with_results(w)
    assert w.sessions.open(session_id)
    lazy = w._deferred_workspace
    calls = []
    monkeypatch.setattr(w.algorithm_tab.video_overlay, "activate", lambda: calls.append(
        (w._session_restoring, lazy.states["processing"])))
    if visible:
        w.tabs.setCurrentWidget(w.algorithm_tab)
    else:
        lazy.request("processing")
    qtbot.waitUntil(lambda: not lazy.busy, timeout=30000)
    assert lazy.ready("processing"), lazy.errors
    assert calls == ([(False, "ready")] if visible else [])


def test_missing_exact_source_fails_only_its_owner_and_keeps_snapshot(window, qtbot):  # noqa: F811
    w, sessions = window, window.sessions
    assert sessions.open(sessions.record["session_id"])
    lazy = w._deferred_workspace
    # A missing requested owner input must not select any other registered RUN.
    lazy.payload["domain"]["consolidated_views"]["analysis"]["selected_run_id"] = "absent-exact-run"
    w.analysis_workspace.restore_state(
        lazy.payload["domain"]["consolidated_views"]["analysis"],
        lazy.prepared.graph["runs"],
        defer_source=True,
    )
    lazy.request("analysis")
    qtbot.waitUntil(lambda: not lazy.busy, timeout=10000)
    assert lazy.states["analysis"] == "failed"
    assert "absent-exact-run" in lazy.errors["analysis"]
    assert w.analysis_workspace.result is None and sessions.record is not None
    assert sessions._snapshot_lease.root.exists()
    assert all(state == "unloaded" for group, state in lazy.states.items() if group != "analysis")


def test_shared_registry_is_prepared_once_and_video_does_not_adopt_twice(window, qtbot, monkeypatch):  # noqa: F811
    from cervical_imu_lab.services.shared_video_registry import SharedVideoRegistry

    w, sessions = window, window.sessions
    assert sessions.open(sessions.record["session_id"])
    lazy = w._deferred_workspace
    original = SharedVideoRegistry.prepare_restore
    calls = []

    def prepare(payload):
        calls.append(True)
        return original(payload)

    monkeypatch.setattr(SharedVideoRegistry, "prepare_restore", prepare)
    for group in ("analysis", "video"):
        lazy.request(group)
        qtbot.waitUntil(lambda: not lazy.busy, timeout=15000)
        assert lazy.ready(group), lazy.errors
    assert calls == [True]
    assert lazy.prepared.video_registry.consumed
    assert not w.algorithm_tab.geometry_controls.tracking_library._suspended


def test_new_live_registry_is_never_replaced_by_deferred_snapshot(window):  # noqa: F811
    from types import SimpleNamespace

    from cervical_imu_lab.services.shared_video_registry import SharedVideoRegistry
    from cervical_imu_lab.ui.deferred_workspace_restore import install_group

    w = window
    token = SharedVideoRegistry.prepare_restore(SharedVideoRegistry().to_dict())
    prepared = SimpleNamespace(graph={"runs": {}}, domain={}, video_registry=token)
    w.shared_video_registry.figures["new-live-evidence"] = {"retain": True}
    with pytest.raises(ValueError, match="cannot replace"):
        install_group(w, {}, None, prepared, "analysis")
    assert w.shared_video_registry.figures == {"new-live-evidence": {"retain": True}}
    assert not token.consumed


def test_save_retains_new_shared_evidence_before_video_editor_hydration(window, qtbot):  # noqa: F811
    from test_shared_video_measurement_invariants import dataset_fixture

    from cervical_imu_lab.ui.session_video import load_shared_video_state

    w, sessions = window, window.sessions
    assert sessions.open(sessions.record["session_id"])
    lazy = w._deferred_workspace
    lazy.request("analysis")
    qtbot.waitUntil(lambda: not lazy.busy, timeout=15000)
    assert lazy.ready("analysis"), lazy.errors
    dataset = dataset_fixture()
    w.shared_video_registry.register_dataset(dataset)
    assert not lazy.ready("video")
    assert sessions.save()
    payload, root, _ = sessions.store.load_snapshot(sessions.record["session_id"])
    assert load_shared_video_state(payload["video"], root)["datasets"][dataset["dataset_sha256"]] == dataset
    assert payload["video"]["tracking_bundle"] == lazy.payload["video"]["tracking_bundle"]


def test_methods_first_restores_exact_ab_without_loading_processing_or_analysis(window, qtbot):  # noqa: F811
    w, sessions = window, window.sessions
    runs = _graph(2)["runs"]
    for result in runs.values():
        w.ledger.commit(result)
    w.current_result = runs["RUN-0"]
    w.analysis_workspace.register_result(runs["RUN-1"], select=True)
    w.runs_tab.set_runs(tuple(runs.values()))
    w.runs_tab.run_a.setCurrentIndex(w.runs_tab.run_a.findData("RUN-0"))
    w.runs_tab.run_b.setCurrentIndex(w.runs_tab.run_b.findData("RUN-1"))
    assert sessions.save()
    assert sessions.open(sessions.record["session_id"])
    lazy = w._deferred_workspace
    lazy.request("methods")
    qtbot.waitUntil(lambda: not lazy.busy, timeout=15000)
    assert lazy.ready("methods"), lazy.errors
    assert w.runs_tab.run_a.currentData() == "RUN-0"
    assert w.runs_tab.run_b.currentData() == "RUN-1"
    assert w.methods_workspace.comparison_table.rowCount() > 3
    assert w.current_result is None and w.analysis_workspace.result is None
    assert all(state == "unloaded" for group, state in lazy.states.items() if group != "methods")
