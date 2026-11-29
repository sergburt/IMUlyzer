"""Separate checked manifests, bounded sequential dispatch and exact saved evidence."""

from threading import Event

import pytest
from PySide6.QtCore import Qt
from test_imu_comparison_dropdowns import _Adapter, _test_evidence

from cervical_imu_lab.estimation.comparison_specs import ComparisonFamily, EvidenceDigest, ScopeKind
from cervical_imu_lab.persistence.comparison_bundle import export_comparison_bundle, load_comparison_bundle
from cervical_imu_lab.services import TrialRecord
from cervical_imu_lab.ui.imu_comparison_workspace import ImuComparisonWorkspace, _ComparisonWorker
from cervical_imu_lab.ui.methods_session import validate_methods_state


@pytest.fixture
def tab(qtbot):
    widget = ImuComparisonWorkspace(adapter=_Adapter(), trials=(
        TrialRecord("E1_1", "E1", "E-to-F", 1, 100),
        TrialRecord("E1_2", "E1", "F-to-E", 1, 100),
    ))
    qtbot.addWidget(widget)
    widget.scope_combo.setCurrentIndex(widget.scope_combo.findData(ScopeKind.COMPLETE_CORPUS))
    yield widget
    widget.shutdown()


def choose(tab, *families):
    tab.family_combo.set_checked_data(tuple(family.value for family in families))


def test_batch_runs_separate_families_for_exact_trials_and_parent(tab, qtbot, tmp_path):
    parent = EvidenceDigest("RUN-4", "c" * 64)
    tab.bind_parent_run(lambda: parent)
    families = (ComparisonFamily.MATCHED_ORIENTATION, ComparisonFamily.RECONSTRUCTION,
                ComparisonFamily.FIXED_PARAMETER_GRID)
    choose(tab, *families)
    tab._lock_manifest()
    assert len(tab._checked_batch) == 3, tab.preflight_label.text()
    planned = tuple(manifest for manifest, _, _ in tab._checked_batch)
    assert [manifest.family for manifest in planned] == list(families)
    assert {manifest.scope.trial_ids for manifest in planned} == {("E1_1", "E1_2")}
    assert {manifest.parent_run for manifest in planned} == {parent}
    assert len({manifest.manifest_sha256 for manifest in planned}) == 3
    captured = []
    tab.comparisonResultReady.connect(captured.append)
    tab._run()
    qtbot.waitUntil(lambda: tab._thread is None, timeout=15000)
    assert len(captured) == 3
    assert tuple(result.manifest for result in captured) == planned
    assert sum(len(result.records) for result in captured) == len(tab.adapter.executed)
    for index, result in enumerate(captured):
        path = tmp_path / f"separate-{index}.zip"
        export_comparison_bundle(result, path)
        restored = load_comparison_bundle(path)
        assert restored.manifest == planned[index]
        assert len(restored.records) == len(result.records)


def test_missing_evidence_blocks_whole_batch_before_any_computation(tab):
    choose(tab, ComparisonFamily.MATCHED_ORIENTATION, ComparisonFamily.STATIC_CALIBRATION)
    tab._lock_manifest()
    assert not tab._checked_batch
    assert not tab.run_button.isEnabled()
    assert "Calibration window" in tab.preflight_label.text()
    tab._run()
    assert not tab.adapter.executed
    _test_evidence(tab)
    tab._lock_manifest()
    assert len(tab._checked_batch) == 2, tab.preflight_label.text()


def test_batch_manifests_equal_individually_checked_studies(tab):
    _test_evidence(tab)
    families = tuple(ComparisonFamily)
    choose(tab, *families)
    tab._lock_manifest()
    assert len(tab._checked_batch) == len(families), tab.preflight_label.text()
    expected = {manifest.family: manifest.manifest_sha256 for manifest, _, _ in tab._checked_batch}
    for family in families:
        choose(tab, family)
        tab.family_combo.setCurrentIndex(tab.family_combo.findData(family))
        tab._lock_manifest()
        assert tab._manifest.manifest_sha256 == expected[family]


def test_empty_batch_and_changed_source_cannot_run(tab):
    choose(tab)
    tab._lock_manifest()
    assert "at least one" in tab.preflight_label.text()
    choose(tab, ComparisonFamily.MATCHED_ORIENTATION, ComparisonFamily.RECONSTRUCTION)
    tab._lock_manifest()
    tab.adapter.comparison_source_digests = lambda ids: {f"trial:{name}": "d" * 64 for name in ids}
    tab._run()
    assert tab._thread is None
    assert not tab.adapter.executed
    assert not tab._checked_batch


def test_cancel_preserves_completed_comparison_and_does_not_start_next(tab):
    choose(tab, ComparisonFamily.MATCHED_ORIENTATION, ComparisonFamily.RECONSTRUCTION)
    tab._lock_manifest()
    completed = []

    class Runner:
        def run(self, manifest, inventory, **kwargs):
            return manifest

    jobs = tuple((Runner(), manifest, inventory, draft) for manifest, inventory, draft in tab._checked_batch)
    worker = _ComparisonWorker(*jobs[0][:3], jobs=jobs)
    worker.completed.connect(lambda key, value: (completed.append(value), worker.cancel()))
    worker.run()
    assert completed == [jobs[0][1]]


def test_fatal_failure_stops_queue_without_dropping_completed_evidence(tab):
    choose(tab, ComparisonFamily.MATCHED_ORIENTATION, ComparisonFamily.RECONSTRUCTION,
           ComparisonFamily.FIXED_PARAMETER_GRID)
    tab._lock_manifest()
    completed, errors, called = [], [], []

    class Runner:
        def run(self, manifest, inventory, **kwargs):
            called.append(manifest)
            if len(called) == 2:
                raise ValueError("fixture fatal failure")
            return manifest

    jobs = tuple((Runner(), manifest, inventory, draft) for manifest, inventory, draft in tab._checked_batch)
    worker = _ComparisonWorker(*jobs[0][:3], jobs=jobs)
    worker.completed.connect(lambda key, result: completed.append(result))
    worker.failed.connect(lambda message, details: errors.append(message))
    worker.run()
    assert len(completed) == 1 and len(called) == 2
    assert errors == ["fixture fatal failure"]


def test_parent_switch_during_batch_keeps_original_parent(tab, qtbot):
    parent = [EvidenceDigest("RUN-4", "c" * 64)]
    tab.bind_parent_run(lambda: parent[0])
    choose(tab, ComparisonFamily.MATCHED_ORIENTATION, ComparisonFamily.RECONSTRUCTION)
    tab._lock_manifest()
    started, release = Event(), Event()
    execute = tab.adapter.execute

    def held(*args, **kwargs):
        started.set()
        assert release.wait(5)
        return execute(*args, **kwargs)

    tab.adapter.execute = held
    captured = []
    tab.comparisonResultReady.connect(captured.append)
    tab._run()
    try:
        qtbot.waitUntil(started.is_set, timeout=3000)
        parent[0] = EvidenceDigest("RUN-5", "d" * 64)
        tab.sync_parent_run()
    finally:
        release.set()
    qtbot.waitUntil(lambda: tab._thread is None, timeout=15000)
    assert len(captured) == 2
    assert {result.manifest.parent_run.name for result in captured} == {"RUN-4"}
    assert tab._result is None


def test_membership_restores_without_execution_and_legacy_stays_single(tab):
    families = (ComparisonFamily.MATCHED_ORIENTATION, ComparisonFamily.RECONSTRUCTION)
    choose(tab, *families)
    state = tab.capture_methods_state()
    validate_methods_state(state)
    choose(tab)
    tab.restore_methods_state(state)
    assert tab.family_combo.checked_data() == tuple(f.value for f in families)
    assert not tab._checked_batch and not tab.run_button.isEnabled()
    state.pop("selected_families")
    validate_methods_state(state)
    tab.restore_methods_state(state)
    assert tab.family_combo.checked_data() == (state["family"],)
    assert not tab.adapter.executed


def test_multiselect_popup_mouse_and_keyboard(tab, qtbot):
    selector = tab.family_combo
    tab.show()
    selector.showPopup()
    row = selector.findData(ComparisonFamily.RECONSTRUCTION)
    index = selector.model().index(row, 0)
    qtbot.mouseClick(selector.view().viewport(), Qt.MouseButton.LeftButton,
                     pos=selector.view().visualRect(index).center())
    assert len(selector.checked_data()) == 2
    assert selector.view().isVisible()
    selector.view().setCurrentIndex(index)
    qtbot.keyClick(selector.view(), Qt.Key.Key_Space)
    assert selector.checked_data() == (ComparisonFamily.MATCHED_ORIENTATION.value,)
    selector.hidePopup()
