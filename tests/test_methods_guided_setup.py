"""Guided Methods setup contracts; execution adapters are deterministic fixtures."""

import pytest
from PySide6.QtCore import Qt
from test_imu_comparison_dropdowns import _Adapter

from cervical_imu_lab.estimation.comparison_specs import ComparisonFamily, ReconstructionMode, ScopeKind
from cervical_imu_lab.services.models import TrialRecord
from cervical_imu_lab.ui.imu_comparison_workspace import ImuComparisonWorkspace


@pytest.fixture
def tab(qtbot):
    widget = ImuComparisonWorkspace(
        adapter=_Adapter(),
        trials=(
            TrialRecord("E1_1", "E1", "E-to-F", 1.0, 100.0),
            TrialRecord("E1_2", "E1", "F-to-E", 1.0, 100.0),
            TrialRecord("E2_1", "E2", "E-to-F", 1.0, 100.0),
        ),
    )
    qtbot.addWidget(widget)
    yield widget
    widget.shutdown()


def test_missing_evidence_keeps_baseline_and_variants_visible(tab):
    tab.family_combo.setCurrentIndex(tab.family_combo.findData(ComparisonFamily.STATIC_CALIBRATION))
    assert tab.variant_table.rowCount() == 2
    assert "review" in tab.variant_table.item(0, 4).text().lower()
    assert tab.variant_table.item(1, 4).text() == "Available"
    assert not tab.static_combo.isEnabled()
    tab.lock_button.click()
    assert not tab.run_button.isEnabled()


def test_comparator_choice_survives_unrelated_shared_setting_change(tab):
    tab.variant_table.item(1, 0).setCheckState(Qt.CheckState.Unchecked)
    selected = tab._variant_selections[ComparisonFamily.MATCHED_ORIENTATION.value]
    tab.reconstruction_combo.setCurrentIndex(
        tab.reconstruction_combo.findData(ReconstructionMode.DISCRETE_FIXED_LINK)
    )
    assert tab._variant_selections[ComparisonFamily.MATCHED_ORIENTATION.value] == selected
    assert tab.variant_table.item(1, 0).checkState() == Qt.CheckState.Unchecked
    tab.lock_button.click()
    assert len(tab._manifest.comparators) == 2


def test_data_qc_selection_is_explicit_frozen_snapshot(tab):
    context = {
        "included_trial_ids": ("E1_1", "E2_1"),
        "source_hashes": {trial.trial_id: "a" * 64 for trial in tab.trials},
    }
    tab._session_context_provider = lambda: context
    tab.scope_combo.setCurrentIndex(tab.scope_combo.findData("data_qc_included"))
    assert tab._selected_trial_ids() == ("E1_1", "E2_1")
    context["included_trial_ids"] = ("E1_2",)
    tab.set_active_trial("E1_2")
    assert tab._selected_trial_ids() == ("E1_1", "E2_1")
    tab.refresh_trials_button.click()
    assert tab._selected_trial_ids() == ("E1_2",)


def test_filter_and_visible_bulk_selection_are_separate(tab):
    tab.trial_filter.setText("E2")
    assert tab._selected_trial_ids() == ("E1_1",)
    tab._select_visible_trials(True)
    assert tab._selected_trial_ids() == ("E1_1", "E2_1")
    assert tab.scope_combo.currentData() == ScopeKind.EXPLICIT_TRIALS
    tab._select_visible_trials(False)
    assert tab._selected_trial_ids() == ("E1_1",)


def test_grid_is_complete_and_attempts_include_baseline(tab):
    tab.family_combo.setCurrentIndex(tab.family_combo.findData(ComparisonFamily.FIXED_PARAMETER_GRID))
    assert tab.variant_table.rowCount() == 28
    assert not tab.reconstruction_combo.isEnabled()
    assert not tab.variant_table.item(1, 0).flags() & Qt.ItemFlag.ItemIsUserCheckable
    tab.lock_button.click()
    assert len(tab._manifest.comparators) == 27
    assert "28 attempts" in tab.preflight_label.text()
    tab.comparator_list.item(0).setCheckState(Qt.CheckState.Unchecked)
    tab.lock_button.click()
    assert not tab.run_button.isEnabled()


def test_source_revision_between_check_and_run_blocks_before_executor(tab):
    tab.lock_button.click()
    assert tab.run_button.isEnabled()
    tab.adapter.comparison_source_digests = lambda ids: {f"trial:{trial}": "e" * 64 for trial in ids}
    tab.run_button.click()
    assert tab._thread is None
    assert not tab.adapter.executed
    assert "source changed" in tab.preflight_label.text()


def test_missing_source_hash_cannot_be_adopted_by_check(tab):
    tab._trial_source_snapshot = {"E1_1": ""}
    tab.lock_button.click()
    assert "no bound source hash" in tab.preflight_label.text()
    assert not tab.run_button.isEnabled()


def test_restore_preserves_frozen_membership_and_requires_check(tab):
    tab.scope_combo.setCurrentIndex(tab.scope_combo.findData(ScopeKind.SERIES_DIRECTION))
    tab.scope_detail_combo.setCurrentIndex(2)
    state = tab.capture_methods_state()
    tab.scope_combo.setCurrentIndex(tab.scope_combo.findData(ScopeKind.COMPLETE_CORPUS))
    tab.restore_methods_state(state)
    assert tab._selected_trial_ids() == ("E2_1",)
    assert tab.scope_detail_combo.currentData() == ("E2_1",)
    assert tab._manifest is None and not tab.run_button.isEnabled()


def test_unavailable_restored_trial_stays_visible_and_blocks(tab):
    state = tab.capture_methods_state()
    state["trial_ids"] = ["MISSING"]
    state["trial_sources"] = {"MISSING": "a" * 64}
    tab.restore_methods_state(state)
    assert tab._selected_trial_ids() == ("MISSING",)
    assert tab.trial_table.item(tab.trial_table.rowCount() - 1, 1).text() == "MISSING"
    tab.lock_button.click()
    assert "unavailable" in tab.preflight_label.text()
    assert not tab.run_button.isEnabled()


def test_axis_import_preserves_session_reviews_and_static_import_switches_atomically(tab, monkeypatch):
    from pathlib import Path

    from test_methods_redesign_acceptance_evidence import _build

    from cervical_imu_lab.estimation.corpus_comparison import (
        ComparisonEvidenceResolver,
        ReviewedStaticInterval,
    )

    snapshot = _build()
    tab._session_evidence_snapshot = snapshot
    tab._resolver = snapshot.to_resolver()
    external = ComparisonEvidenceResolver(
        reviewed_static={"E1_1": ReviewedStaticInterval("E1_1", 0.0, 0.5, "d" * 64)}
    )
    monkeypatch.setattr(ComparisonEvidenceResolver, "from_json_files", lambda **_kwargs: external)
    tab._reload_evidence(shared_axes_paths=(Path("synthetic_axes.json"),))
    assert tab._session_evidence_snapshot is snapshot
    assert tab._resolver.reviewed_static["E1_1"].evidence_sha256 == snapshot.snapshot_sha256
    tab._reload_evidence(reviewed_static_path=Path("synthetic_review.json"), replace_static=True)
    assert tab._session_evidence_snapshot is None
    assert tab._resolver.reviewed_static["E1_1"].evidence_sha256 == "d" * 64
    saved_resolver = tab._resolver
    saved_path = tab._reviewed_static_path
    monkeypatch.setattr(
        ComparisonEvidenceResolver,
        "from_json_files",
        lambda **_kwargs: (_ for _ in ()).throw(ValueError("bad schema")),
    )
    monkeypatch.setattr(
        "cervical_imu_lab.ui.imu_comparison_workspace.QMessageBox.critical", lambda *_args: None
    )
    tab._reload_evidence(reviewed_static_path=Path("invalid.json"), replace_static=True)
    assert tab._resolver is saved_resolver
    assert tab._reviewed_static_path == saved_path


def test_same_manifest_distinct_execution_receipts_remain_selectable(tab):
    from dataclasses import replace

    from test_imu_comparison_figures import _configuration, _matched_dataset

    from cervical_imu_lab.estimation.comparison_specs import OrientationEstimator
    from cervical_imu_lab.services.comparison_registry import comparison_execution_key

    first = _matched_dataset(_configuration(OrientationEstimator.GYRO_ONLY, diagnostic_only=True)).result
    second = replace(first, runtime_seconds=first.runtime_seconds + 1)
    tab.set_result_choices({"legacy-one": first, "legacy-two": second})
    assert len(tab._available_results) == 2
    assert tab._result is None  # refreshing a catalogue never chooses its first row
    tab.executed_result_combo.setCurrentIndex(
        tab.executed_result_combo.findData(comparison_execution_key(first))
    )
    assert tab._result is first
    tab.executed_result_combo.setCurrentIndex(
        tab.executed_result_combo.findData(comparison_execution_key(second))
    )
    assert tab._result is second
    assert tab.capture_methods_state()["displayed_result_id"] == comparison_execution_key(second)
    assert "receipt" in tab.executed_identity.text()


def test_missing_executed_receipt_survives_restore_and_catalogue_refresh(tab):
    state = tab.capture_methods_state()
    state["displayed_result_id"] = "IMUCMP-missing@" + "f" * 64
    tab.restore_methods_state(state)
    tab.set_result_choices({})
    assert tab._result is None
    assert tab.capture_methods_state()["displayed_result_id"] == state["displayed_result_id"]
    assert "Unavailable" in tab.executed_identity.text()


def test_trial_status_identifies_missing_protected_evidence_without_execution(tab):
    tab.family_combo.setCurrentIndex(tab.family_combo.findData(ComparisonFamily.FUNCTIONAL_AXIS))
    assert "Protected-axis selection missing" in tab.trial_table.item(0, 3).text()
    assert "Available" not in tab.trial_table.item(0, 3).text()
    assert not tab.adapter.executed


def test_axis_selectors_reuse_items_without_replaying_user_changes(tab, monkeypatch):
    tab._selected_trial_snapshot = ("E1_1", "E1_2")
    tab._axis_trial_mapping = {"E1_1": "a" * 64}
    tab._populate_axis_mapping()
    first = tab.axis_mapping_table.item(0, 1)
    second = tab.axis_mapping_table.item(1, 1)
    calls = []
    monkeypatch.setattr(tab, "_axis_trial_changed", lambda *args: calls.append(args))
    tab._populate_axis_mapping()
    assert tab.axis_mapping_table.item(0, 1) is first
    assert tab.axis_mapping_table.item(1, 1) is second
    assert tab.axis_mapping_table.cellWidget(0, 1) is None
    assert first.data(Qt.ItemDataRole.UserRole) == "a" * 64
    assert "Unavailable" in first.text()
    assert calls == []
    # Restored changes update items, including missing identities, without editors.
    tab._axis_trial_mapping["E1_1"] = "b" * 64
    tab._populate_axis_mapping()
    assert first.data(Qt.ItemDataRole.UserRole) == "b" * 64
    assert calls == []
    delegate = tab.axis_mapping_table.itemDelegateForColumn(1)
    index = tab.axis_mapping_table.model().index(0, 1)
    editor = delegate.createEditor(tab.axis_mapping_table, None, index)
    delegate.setEditorData(editor, index)
    assert editor.currentData() == "b" * 64
    assert editor.findData("a" * 64) == -1
    editor.setCurrentIndex(0)
    delegate.setModelData(editor, tab.axis_mapping_table.model(), index)
    assert calls == [("E1_1", None)]
    editor.deleteLater()
    assert not tab.adapter.executed


def test_axis_selector_reorder_rebinds_callbacks_to_exact_trial(tab, monkeypatch):
    tab._selected_trial_snapshot = ("E1_1", "E1_2")
    tab._axis_trial_mapping = {"E1_1": "a" * 64, "E1_2": "b" * 64}
    tab._populate_axis_mapping()
    calls = []
    monkeypatch.setattr(tab, "_axis_trial_changed", lambda *args: calls.append(args))
    tab._selected_trial_snapshot = ("E1_2", "E1_1")
    tab._populate_axis_mapping()
    assert tab.axis_mapping_table.item(0, 0).text() == "E1_2"
    index = tab.axis_mapping_table.model().index(0, 1)
    delegate = tab.axis_mapping_table.itemDelegateForColumn(1)
    editor = delegate.createEditor(tab.axis_mapping_table, None, index)
    delegate.setEditorData(editor, index)
    assert editor.currentData() == "b" * 64
    editor.setCurrentIndex(0)
    delegate.setModelData(editor, tab.axis_mapping_table.model(), index)
    assert calls == [("E1_2", None)]
    editor.deleteLater()
    tab._selected_trial_snapshot = ()
    tab._populate_axis_mapping()
    assert tab.axis_mapping_table.rowCount() == 0


def test_axis_selector_refreshes_metadata_and_preserves_blocked_signals(tab, monkeypatch):
    from types import SimpleNamespace

    tab._selected_trial_snapshot = ("E1_1",)
    tab._axis_trial_mapping = {"E1_1": "a" * 64}
    axes = {"a" * 64: SimpleNamespace(contributing_trial_ids=("calibration-A",))}
    tab._resolver = SimpleNamespace(shared_axes=axes)
    monkeypatch.setattr(tab, "_axis_artifact_details", lambda _: "first details")
    tab._populate_axis_mapping()
    item = tab.axis_mapping_table.item(0, 1)
    assert "calibration-A" in item.text()
    tab.axis_mapping_table.blockSignals(True)
    tab.axis_mapping_table.setUpdatesEnabled(False)
    axes["a" * 64].contributing_trial_ids = ("calibration-B",)
    monkeypatch.setattr(tab, "_axis_artifact_details", lambda _: "changed details")
    tab._populate_axis_mapping()
    assert tab.axis_mapping_table.item(0, 1) is item
    assert "calibration-B" in item.text()
    assert item.toolTip() == "changed details"
    assert tab.axis_mapping_table.signalsBlocked()
    assert not tab.axis_mapping_table.updatesEnabled()


def test_hidden_axis_mapping_builds_no_selectors_and_capture_uses_domain(tab, monkeypatch):
    from cervical_imu_lab.ui import imu_comparison_workspace as module

    tab._selected_trial_snapshot = tuple(f"trial-{i}" for i in range(22))
    tab._axis_trial_mapping = {"trial-0": "a" * 64, "trial-21": "b" * 64}

    def forbidden(*args, **kwargs):
        raise AssertionError("Hidden historical table must not allocate row selectors")

    monkeypatch.setattr(module, "QComboBox", forbidden)
    tab._populate_axis_mapping()
    assert tab.axis_mapping_table.rowCount() == 22
    assert not tab.axis_mapping_table.isVisible()
    assert all(tab.axis_mapping_table.cellWidget(row, 1) is None for row in range(22))
    assert tab.capture_methods_state()["axis_mapping"] == tab._axis_trial_mapping
    # Domain can change before the display refresh; save must not read old text.
    tab._axis_trial_mapping["trial-0"] = "c" * 64
    assert tab.axis_mapping_table.item(0, 1).data(Qt.ItemDataRole.UserRole) == "a" * 64
    assert tab.capture_methods_state()["axis_mapping"]["trial-0"] == "c" * 64
    tab.axis_mapping_table.show()  # Showing items does not construct 22 selectors either.
    assert all(tab.axis_mapping_table.cellWidget(row, 1) is None for row in range(22))


def test_axis_delegate_keeps_unavailable_choice_and_commits_explicit_change_once(tab, monkeypatch):
    from types import SimpleNamespace

    tab._selected_trial_snapshot = ("E1_1", "E1_2")
    tab._axis_trial_mapping = {"E1_1": "a" * 64}
    tab._resolver = SimpleNamespace(shared_axes={
        "b" * 64: SimpleNamespace(contributing_trial_ids=("calibration",))})
    monkeypatch.setattr(tab, "_axis_artifact_details", lambda _: "fixture")
    monkeypatch.setattr(tab, "_refresh_family_choices", lambda: None)
    monkeypatch.setattr(tab, "_populate_trial_table", lambda: None)
    tab._populate_axis_mapping()
    table = tab.axis_mapping_table
    delegate = table.itemDelegateForColumn(1)
    index = table.model().index(0, 1)
    editor = delegate.createEditor(table, None, index)
    delegate.setEditorData(editor, index)
    assert editor.currentData() == "a" * 64
    assert "Unavailable" in editor.currentText()
    delegate.setModelData(editor, table.model(), index)
    assert tab._axis_trial_mapping == {"E1_1": "a" * 64}
    calls = []
    actual = tab._axis_trial_changed

    def change(*args):
        calls.append(args)
        actual(*args)

    monkeypatch.setattr(tab, "_axis_trial_changed", change)
    editor.setCurrentIndex(0)
    delegate.setModelData(editor, table.model(), index)
    delegate.setModelData(editor, table.model(), index)  # Focus-out after activated.
    assert calls == [("E1_1", None)]
    assert tab._axis_trial_mapping == {}
    assert table.item(0, 1).data(Qt.ItemDataRole.UserRole) is None
    assert table.item(1, 1).data(Qt.ItemDataRole.UserRole) is None
    assert tab.capture_methods_state()["axis_mapping"] == {}
    editor.setCurrentIndex(editor.findData("b" * 64))
    delegate.setModelData(editor, table.model(), index)
    assert tab._axis_trial_mapping == {"E1_1": "b" * 64}
    assert table.item(0, 1).data(Qt.ItemDataRole.UserRole) == "b" * 64
    assert table.item(1, 1).data(Qt.ItemDataRole.UserRole) is None
    assert calls == [("E1_1", None), ("E1_1", "b" * 64)]
    assert not tab.adapter.executed
    editor.deleteLater()
