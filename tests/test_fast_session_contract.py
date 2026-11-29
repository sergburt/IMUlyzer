"""Independent metadata/lazy ownership acceptance, without scientific recompute."""

from dataclasses import replace
from threading import Event

import pytest
from test_run_result_bundle import _result
from test_workspace_transaction import window  # noqa: F401

from cervical_imu_lab.persistence.session_history import RunHistoryCatalogue, load_session_graph
from cervical_imu_lab.ui.deferred_workspace import DOMAIN_GROUP, GRAPH_GROUP, SETTINGS_GROUP, VIEW_GROUP
from cervical_imu_lab.ui.deferred_workspace_restore import prepare_group


def _saved_with_results(w):
    a = replace(_result(), run_id="contract-A", generation_id=100)
    b = replace(_result(), run_id="contract-B", generation_id=101)
    for result in (a, b):
        w.ledger.commit(result)
    w.current_result = a
    w.analysis_workspace.register_result(b, select=True)
    w.algorithm_tab.auto_preview.setChecked(False)
    assert w.sessions.save()
    session_id = w.sessions.record["session_id"]
    payload, root, _ = w.sessions.store.load_snapshot(session_id)
    return session_id, payload, root, a, b


def _bytes(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_metadata_open_resolves_zero_runs_and_unhydrated_save_preserves_exact_owners(
    window, monkeypatch,  # noqa: F811
):
    w = window
    session_id, before, source, a, b = _saved_with_results(w)
    original_files = _bytes(source)
    original_graph = load_session_graph(source / before["result_graph"], verify_all=False)

    def forbidden(*_args, **_kwargs):
        pytest.fail("Metadata open/unhydrated save materialised a numerical RUN")

    monkeypatch.setattr(RunHistoryCatalogue, "resolve", forbidden)
    assert w.sessions.open(session_id)
    owner = w._deferred_workspace
    assert all(state == "unloaded" for state in owner.states.values())
    assert w.current_result is None
    assert set(w._session_run_catalogue) == {a.run_id, b.run_id}
    state = w.sessions._consolidated_state(include_evidence=False)
    for key in VIEW_GROUP:
        assert state.get(key) == before["domain"]["consolidated_views"].get(key)
    assert w.sessions.save()
    after, saved, _ = w.sessions.store.load_snapshot(session_id)
    for key in SETTINGS_GROUP:
        assert after["settings"].get(key) == before["settings"].get(key), key
    for key in DOMAIN_GROUP:
        assert after["domain"].get(key) == before["domain"].get(key), key
    for key in VIEW_GROUP:
        assert after["domain"]["consolidated_views"].get(key) == (
            before["domain"]["consolidated_views"].get(key)), key
    saved_graph = load_session_graph(saved / after["result_graph"], verify_all=False)
    for key in GRAPH_GROUP:
        assert repr(saved_graph.get(key)) == repr(original_graph.get(key)), key
    assert _bytes(source) == original_files
    for entry in original_graph["runs"].descriptors.values():
        assert (saved / "workspace" / entry.artifact).read_bytes() == (
            source / "workspace" / entry.artifact).read_bytes()


def test_analysis_preparation_loads_only_its_exact_selected_run(window, monkeypatch):  # noqa: F811
    w = window
    session_id, _, _, a, b = _saved_with_results(w)
    assert w.sessions.open(session_id)
    owner = w._deferred_workspace
    calls = []
    original = RunHistoryCatalogue.resolve

    def counted(catalogue, identity):
        calls.append(identity)
        return original(catalogue, identity)

    monkeypatch.setattr(RunHistoryCatalogue, "resolve", counted)
    prepared = prepare_group(owner.payload, owner.root, owner.prepared, "analysis", Event())
    assert calls == [b.run_id]
    assert prepared.graph["runs"][b.run_id].run_id == b.run_id
    assert w.current_result is None
    assert w._session_run_catalogue.state(a.run_id) == "unloaded"


def test_partially_hydrated_save_keeps_other_owner_state_and_artifacts(window, qtbot):  # noqa: F811
    w = window
    session_id, before, source, a, b = _saved_with_results(w)
    original_files = _bytes(source)
    assert w.sessions.open(session_id)
    owner = w._deferred_workspace
    owner.request("analysis")
    qtbot.waitUntil(lambda: not owner.busy, timeout=15000)
    assert owner.ready("analysis"), owner.errors
    assert w.analysis_workspace._result.run_id == b.run_id
    w.analysis_workspace.open_view("geometry")
    assert w.sessions.save()
    after, saved, _ = w.sessions.store.load_snapshot(session_id)
    assert after["domain"]["consolidated_views"]["analysis"]["view"] == "geometry"
    for key, group in DOMAIN_GROUP.items():
        if group != "analysis":
            assert after["domain"].get(key) == before["domain"].get(key), key
    for key, group in SETTINGS_GROUP.items():
        if group != "analysis":
            assert after["settings"].get(key) == before["settings"].get(key), key
    graph = load_session_graph(saved / after["result_graph"], verify_all=False)
    assert graph["current_id"] == a.run_id
    assert set(graph["runs"]) == {a.run_id, b.run_id}
    assert _bytes(source) == original_files
    for entry in graph["runs"].descriptors.values():
        assert (saved / "workspace" / entry.artifact).read_bytes() == (
            source / "workspace" / entry.artifact).read_bytes()


def test_methods_hydrates_exact_parent_without_loading_hidden_analysis(window, qtbot):  # noqa: F811
    from cervical_imu_lab.ui.methods_run_binding import primary_run_result

    w = window
    session_id, _, _, a, b = _saved_with_results(w)
    assert w.sessions.open(session_id)
    owner = w._deferred_workspace
    assert primary_run_result(w) is None
    owner.prepared.graph["comparison_source_ids"] = [a.run_id, b.run_id]
    owner.request("methods")
    qtbot.waitUntil(lambda: not owner.busy, timeout=15000)
    assert owner.ready("methods"), owner.errors
    assert primary_run_result(w).run_id == b.run_id
    assert w.analysis_workspace.result is None
    assert not owner.ready("analysis")
    assert w._session_run_catalogue.state(a.run_id) == "unloaded"


def _gate_late_preparation(monkeypatch):
    from cervical_imu_lab.ui import deferred_workspace_restore as restore

    entered, release = Event(), Event()
    original = restore.prepare_group

    def delayed(*args, **kwargs):
        result = original(*args, **kwargs)
        entered.set()
        # Deliberately return a successful late result after cancellation, as a
        # non-interruptible decoder could. The UI installation gate must reject it.
        if not release.wait(30):
            raise TimeoutError("Controlled hydration test was not released")
        return result

    monkeypatch.setattr(restore, "prepare_group", delayed)
    monkeypatch.setattr(restore, "install_group",
                        lambda *_a, **_k: pytest.fail("Cancelled/stale worker installed a view"))
    return entered, release


def test_inflight_cancel_discards_late_result_and_keeps_snapshot_lease(
    window, qtbot, monkeypatch,  # noqa: F811
):
    w = window
    session_id, _, source, _, _ = _saved_with_results(w)
    source_bytes = _bytes(source)
    assert w.sessions.open(session_id)
    owner, lease = w._deferred_workspace, w.sessions._snapshot_lease
    metadata = w.analysis_workspace.capture_state()
    entered, release = _gate_late_preparation(monkeypatch)
    try:
        owner.request("analysis")
        qtbot.waitUntil(entered.is_set, timeout=15000)
        owner.cancel("analysis")
        assert owner.busy and not lease._closed
        lease.assert_intact()
    finally:
        release.set()
    qtbot.waitUntil(lambda: not owner.busy, timeout=15000)
    assert owner.states["analysis"] == "unloaded"
    assert w.analysis_workspace.result is None
    assert w.analysis_workspace.capture_state() == metadata
    assert w.sessions.record["session_id"] == session_id
    assert not lease._closed
    assert _bytes(source) == source_bytes


def test_retired_owner_keeps_lease_until_inflight_worker_exits(
    window, qtbot, monkeypatch,  # noqa: F811
):
    from cervical_imu_lab.ui.workspace_transaction import retire_pending_workspaces

    w = window
    session_id, _, source, _, _ = _saved_with_results(w)
    source_bytes = _bytes(source)
    assert w.sessions.open(session_id)
    old, lease = w._deferred_workspace, w.sessions._snapshot_lease
    entered, release = _gate_late_preparation(monkeypatch)
    future = None
    try:
        old.request("analysis")
        future = old._jobs["analysis"][0]
        qtbot.waitUntil(entered.is_set, timeout=15000)
        # Ordinary UI blocks a switch during active work. Exercise the stronger
        # owner-retirement safety boundary even if a caller bypasses that guard.
        monkeypatch.setattr(w.sessions, "can_leave", lambda: True)
        assert w.sessions.open(session_id)
        new = w._deferred_workspace
        assert new is not old and old._closed
        assert not lease._closed
        assert w.sessions._snapshot_lease is not lease
        assert not future.done()
        assert w._retired_workspace_owners
        lease.assert_intact()
    finally:
        release.set()
    qtbot.waitUntil(future.done, timeout=15000)
    old._poll()  # Its stopped timer may still have had a queued callback.
    assert w._deferred_workspace is new and w.analysis_workspace.result is None
    assert new.states["analysis"] == "unloaded"
    assert retire_pending_workspaces(w)
    assert lease._closed and not w.sessions._snapshot_lease._closed
    assert _bytes(source) == source_bytes
