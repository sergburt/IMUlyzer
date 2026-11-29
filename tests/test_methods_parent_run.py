"""Synthetic parent-RUN ownership, persistence, cache and UI regressions."""

from dataclasses import replace

import pytest
from PySide6.QtWidgets import QLabel
from test_analysis_workspace import source
from test_imu_comparison_dropdowns import _Adapter as UiAdapter
from test_imu_comparison_runner_bundle import _Adapter, _inventory, _manifest

from cervical_imu_lab.estimation.comparison_runner import BoundedAttemptCache, OfflineComparisonRunner
from cervical_imu_lab.estimation.comparison_specs import EvidenceDigest
from cervical_imu_lab.persistence.comparison_bundle import (
    _parse_manifest,
    export_comparison_bundle,
    load_comparison_bundle,
)
from cervical_imu_lab.services import DemoWorkbenchAdapter, TrialRecord
from cervical_imu_lab.services.comparison_registry import comparison_execution_key, register_execution
from cervical_imu_lab.ui.imu_comparison_workspace import ImuComparisonWorkspace
from cervical_imu_lab.ui.methods_session import refresh_methods_catalogue, restore_methods_view
from cervical_imu_lab.ui.workbench import WorkbenchWindow


def execute(parent):
    manifest = replace(_manifest(), parent_run=parent)
    return OfflineComparisonRunner(_Adapter()).run(manifest, _inventory(manifest))


def test_parent_identity_is_hash_bound_and_bundle_preserved(tmp_path):
    legacy = _manifest()
    assert "parent_run" not in legacy.to_dict()
    assert _parse_manifest(legacy.to_dict()).manifest_sha256 == legacy.manifest_sha256
    a = execute(EvidenceDigest("RUN-A", "a" * 64))
    b = execute(EvidenceDigest("RUN-B", "a" * 64))
    changed = replace(a.manifest, parent_run=EvidenceDigest("RUN-A", "b" * 64))
    assert (
        len(
            {
                legacy.manifest_sha256,
                a.manifest.manifest_sha256,
                b.manifest.manifest_sha256,
                changed.manifest_sha256,
            }
        )
        == 4
    )
    destination = tmp_path / "methods.zip"
    export_comparison_bundle(a, destination)
    restored = load_comparison_bundle(destination)
    assert restored.manifest.parent_run == a.manifest.parent_run
    assert comparison_execution_key(restored) == comparison_execution_key(a)


def test_new_parent_requires_new_execution_even_with_identical_data():
    adapter = _Adapter()
    runner = OfflineComparisonRunner(adapter, cache=BoundedAttemptCache(max_entries=32, max_bytes=100000))
    a = replace(_manifest(), parent_run=EvidenceDigest("RUN-A", "a" * 64))
    b = replace(a, parent_run=EvidenceDigest("RUN-B", "a" * 64))
    runner.run(a, _inventory(a))
    first = len(adapter.calls)
    runner.run(a, _inventory(a))
    assert len(adapter.calls) == first
    runner.run(b, _inventory(b))
    assert len(adapter.calls) == first * 2


@pytest.fixture
def tab(qtbot):
    widget = ImuComparisonWorkspace(
        adapter=UiAdapter(),
        trials=(
            TrialRecord("E1_1", "E1", "E-to-F", 1.0, 100.0),
            TrialRecord("E1_2", "E1", "F-to-E", 1.0, 100.0),
        ),
    )
    qtbot.addWidget(widget)
    yield widget
    widget.shutdown()


def test_switch_parent_filters_studies_and_clears_stale_results(tab):
    a = execute(EvidenceDigest("RUN-A", "a" * 64))
    b = execute(EvidenceDigest("RUN-B", "b" * 64))
    legacy = execute(None)
    selected = [a.manifest.parent_run]
    tab.bind_parent_run(lambda: selected[0])
    tab.set_result_choices({comparison_execution_key(r): r for r in (a, b, legacy)})
    tab.sync_parent_run(force=True)
    assert tab._result is a
    assert tab.executed_result_combo.count() == 4
    assert tab.executed_result_combo.itemText(1) == "RUN-A-1"
    assert tab.executed_result_combo.itemText(2) == "RUN-B-1"
    selected[0] = EvidenceDigest("RUN-C", "c" * 64)
    tab.sync_parent_run()
    assert tab._result is None
    assert tab.attempt_table.rowCount() == 0
    assert tab.metrics_table.rowCount() == 0
    assert not tab.render_button.isEnabled()
    assert "not run for this RUN" in tab.result_summary.text()
    assert tab.executed_result_combo.count() == 4
    assert len(tab._available_results) == 3
    selected[0] = b.manifest.parent_run
    tab.sync_parent_run()
    assert tab._result is b
    selected[0] = a.manifest.parent_run
    tab.sync_parent_run()
    assert tab._result is a


def test_explicit_historical_view_preserves_source_but_not_completion(tab):
    from types import SimpleNamespace

    from cervical_imu_lab.ui.session_facts import _comparison_fact

    result = execute(EvidenceDigest("RUN-OLD::causal_vqf", "a" * 64))
    tab.chrome = SimpleNamespace(names=SimpleNamespace(names={"RUN-OLD": "RUN-20260925-5"}))
    selected = [EvidenceDigest("RUN-NEW::causal_vqf", "b" * 64)]
    tab.bind_parent_run(lambda: selected[0])
    key = comparison_execution_key(result)
    tab.set_result_choices({key: result})
    tab.sync_parent_run(force=True)
    assert tab._result is None  # Browsing the registry is not an implicit selection.
    tab.executed_result_combo.setCurrentIndex(tab.executed_result_combo.findData(key))
    assert tab._result is result
    assert not tab.findChildren(QLabel, "methodsHistoricalNotice")
    assert tab.executed_result_combo.currentText() == "RUN-20260925-5-1"
    assert "source RUN-20260925-5" in tab.executed_identity.text()
    assert "Not calculated for the selected RUN" in tab.executed_result_combo.toolTip()
    assert not tab.result_matches_parent(result)
    assert not _comparison_fact(SimpleNamespace(imu_comparison_tab=tab))["ready"]
    tab.sync_parent_run(force=True)
    assert tab._result is result  # Refresh retains an explicit view in this parent context.
    assert comparison_execution_key(result) == key
    assert result.manifest.parent_run.name == "RUN-OLD::causal_vqf"
    with pytest.raises(ValueError, match="changed after Check"):
        tab.validate_parent_run(result.manifest)
    selected[0] = EvidenceDigest("RUN-OTHER", "c" * 64)
    tab.sync_parent_run()
    assert tab._result is None  # It is not silently carried to another RUN.
    assert not tab.findChildren(QLabel, "methodsHistoricalNotice")


def test_historical_view_state_requires_explicit_matching_receipt(tab):
    from cervical_imu_lab.ui.methods_session import validate_methods_state

    result = execute(EvidenceDigest("RUN-OLD", "a" * 64))
    tab.bind_parent_run(lambda: EvidenceDigest("RUN-NEW", "b" * 64))
    key = comparison_execution_key(result)
    tab.set_result_choices({key: result})
    tab.executed_result_combo.setCurrentIndex(tab.executed_result_combo.findData(key))
    state = tab.capture_methods_state()
    validate_methods_state(state)
    tab._result = None
    tab._historical_view = None
    tab.restore_methods_state(state)
    tab.sync_parent_run(force=True)
    assert tab._result is result
    assert tab.historical_view_allowed(result)
    assert state["historical_view"]["view_parent"]["name"] == "RUN-NEW"
    invalid = {**state, "historical_view": {**state["historical_view"], "execution_key": "other"}}
    with pytest.raises(ValueError, match="exact execution"):
        validate_methods_state(invalid)


def test_study_labels_number_receipts_per_original_root_before_parent_filtering(tab):
    from types import SimpleNamespace

    from PySide6.QtCore import Qt

    a = execute(EvidenceDigest("RUN-A::causal_vqf", "a" * 64))
    again = replace(a, runtime_seconds=a.runtime_seconds + 1)
    b = execute(EvidenceDigest("RUN-B::causal_vqf", "b" * 64))
    tab.chrome = SimpleNamespace(names=SimpleNamespace(names={
        "RUN-A": "RUN-20260925-5", "RUN-B": "RUN-20260927-3",
    }))
    selected = [a.manifest.parent_run]
    tab.bind_parent_run(lambda: selected[0])
    registry = {comparison_execution_key(r): r for r in (a, b, again)}
    tab.set_result_choices(registry)
    expected = {
        comparison_execution_key(a): "RUN-20260925-5-1",
        comparison_execution_key(again): "RUN-20260925-5-2",
        comparison_execution_key(b): "RUN-20260927-3-1",
    }
    for parent in (b.manifest.parent_run, a.manifest.parent_run):
        selected[0] = parent
        tab.sync_parent_run(force=True)
        combo = tab.executed_result_combo
        assert {combo.itemData(i): combo.itemText(i) for i in range(1, combo.count())} == expected
        for identity, result in registry.items():
            tooltip = combo.itemData(combo.findData(identity), Qt.ItemDataRole.ToolTipRole)
            assert result.manifest.parent_run.name in tooltip
            assert identity in tooltip
            assert ("Historical study" in tooltip) == (result.manifest.parent_run != parent)


def test_historical_export_keeps_original_parent(tab, tmp_path):
    result = execute(EvidenceDigest("RUN-OLD", "a" * 64))
    tab.bind_parent_run(lambda: EvidenceDigest("RUN-NEW", "b" * 64))
    key = comparison_execution_key(result)
    tab.set_result_choices({key: result})
    tab.executed_result_combo.setCurrentIndex(tab.executed_result_combo.findData(key))
    target = tmp_path / "historical.imucmp"
    export_comparison_bundle(tab._result, target)
    restored = load_comparison_bundle(target)
    assert restored.manifest.parent_run == result.manifest.parent_run
    assert comparison_execution_key(restored) == key


def test_historical_view_survives_session_reopen_without_changing_active_run(qtbot, tmp_path):
    from session_hydration_helpers import hydrate_saved_views

    from cervical_imu_lab.ui.session_facts import _comparison_fact

    window = WorkbenchWindow(
        DemoWorkbenchAdapter(), tmp_path, session_root=tmp_path / "library", restore_session=False
    )
    qtbot.addWidget(window)
    window.sessions.can_close = lambda: True
    window.sessions.can_leave = lambda: True
    window.sessions.timer.stop()
    window.sessions.recovery_timer.stop()
    assert window.sessions.new("Historical inspection", "imu")
    for name in ("RUN-A", "RUN-B"):
        run = replace(source.__wrapped__(), run_id=name)
        window.ledger.commit(run)
        window.analysis_workspace.register_result(run)
    window.analysis_workspace.select_result("RUN-A")
    tab = window.imu_comparison_tab
    result = execute(tab.current_parent_run())
    key = comparison_execution_key(result)
    register_execution(window._session_comparison_results, result)
    window.analysis_workspace.select_result("RUN-B")
    refresh_methods_catalogue(window)
    tab.executed_result_combo.setCurrentIndex(tab.executed_result_combo.findData(key))
    assert tab.historical_view_allowed(result)
    assert not _comparison_fact(window)["ready"]
    assert window.sessions.save()
    session_id = window.sessions.record["session_id"]
    assert window.sessions.new("Other", "imu")
    assert window.sessions.open(session_id)
    hydrate_saved_views(window, qtbot, "methods")
    restored = window.imu_comparison_tab
    assert restored.current_parent_run().name == "RUN-B"
    assert restored._result.manifest.parent_run.name == "RUN-A"
    assert comparison_execution_key(restored._result) == key
    assert restored.historical_view_allowed(restored._result)
    assert not restored.findChildren(QLabel, "methodsHistoricalNotice")
    assert "Historical study" in restored.executed_result_combo.toolTip()
    assert not _comparison_fact(window)["ready"]
    window.close()


def test_parent_change_during_worker_keeps_output_with_original_parent(tab):
    a = execute(EvidenceDigest("RUN-A", "a" * 64))
    selected = [EvidenceDigest("RUN-B", "b" * 64)]
    tab.bind_parent_run(lambda: selected[0])
    tab._running_manifest_sha256 = a.manifest.manifest_sha256
    received = []
    tab.comparisonResultReady.connect(received.append)
    tab._set_result(a.manifest.manifest_sha256, a)
    assert received == [a]
    assert tab._result is None
    assert received[0].manifest.parent_run.name == "RUN-A"


def test_parent_required_at_check_and_source_snapshot_must_match(tab):
    selected = [None]
    tab.bind_parent_run(lambda: selected[0])
    tab._lock_manifest()
    assert tab._manifest is None
    assert "committed main RUN" in tab.preflight_label.text()
    selected[0] = EvidenceDigest("RUN-A", "a" * 64)
    tab.sync_parent_run()
    parent = replace(source.__wrapped__(), source_hashes={"E1_1": tab._trial_source_snapshot["E1_1"]})
    tab._parent_source_provider = lambda: parent
    tab._lock_manifest()
    assert tab._manifest is None
    assert "lacks frozen calibration/axis evidence" in tab.preflight_label.text()
    # Historical parent studies can still be checked for ownership, but the
    # old RUN cannot silently provide freshly re-estimated preparation.
    checked = replace(_manifest(), parent_run=selected[0])
    selected[0] = EvidenceDigest("RUN-B", "b" * 64)
    with pytest.raises(ValueError, match="changed after Check"):
        tab.validate_parent_run(checked)
    tab._trial_source_snapshot["E1_1"] = "0" * 64
    with pytest.raises(ValueError, match="source does not match"):
        tab.validate_parent_sources()


def test_workbench_run_selector_and_saved_methods_restore(qtbot, tmp_path):
    window = WorkbenchWindow(
        DemoWorkbenchAdapter(), tmp_path, session_root=tmp_path / "library", restore_session=False
    )
    qtbot.addWidget(window)
    window.sessions.can_close = lambda: True
    window.sessions.can_leave = lambda: True
    window.sessions.timer.stop()
    window.sessions.recovery_timer.stop()
    assert window.sessions.new("Parent binding", "imu")
    for name in ("RUN-A", "RUN-B"):
        run = replace(source.__wrapped__(), run_id=name)
        window.ledger.commit(run)
        window.analysis_workspace.register_result(run)
    window.analysis_workspace.select_result("RUN-A")
    tab = window.imu_comparison_tab
    result = execute(tab.current_parent_run())
    register_execution(window._session_comparison_results, result)
    refresh_methods_catalogue(window)
    tab.sync_parent_run(force=True)
    assert tab._result is result
    window.tabs.setCurrentWidget(window.methods_workspace)
    window.chrome.sync()
    assert window.chrome.selector.currentData()["id"] == "RUN-A"
    saved = tab.capture_methods_state()
    window.analysis_workspace.select_result("RUN-B")
    assert tab._result is None
    restore_methods_view(window, saved)
    assert tab._result is None  # Old selected receipt cannot override a new parent.
    window.analysis_workspace.select_result("RUN-A")
    assert tab._result is result
    assert not any(
        "Stage K evidence is investigated" in label.text()
        for label in window.analysis_workspace.findChildren(QLabel)
    )
    assert window.sessions.save()
    session_id = window.sessions.record["session_id"]
    assert window.sessions.new("Other", "imu")
    assert window.sessions.open(session_id)
    from session_hydration_helpers import hydrate_saved_views

    hydrate_saved_views(window, qtbot, "methods")
    restored = window.imu_comparison_tab
    assert restored.current_parent_run().name == "RUN-A"
    assert restored._result.manifest.parent_run == restored.current_parent_run()
    assert comparison_execution_key(restored._result) == comparison_execution_key(result)
    window.close()
