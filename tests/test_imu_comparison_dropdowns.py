"""Exercise real Qt dropdown values through configuration, locking and dispatch."""

import numpy as np
import pytest
from PySide6.QtCore import Qt

from cervical_imu_lab.estimation.comparison_runner import AttemptOutput
from cervical_imu_lab.estimation.comparison_specs import (
    CommonPipelineSpec,
    ComparisonFamily,
    ComparisonMode,
    EvidenceDigest,
    FunctionalAxisSource,
    OrientationEstimator,
    ReconstructionMode,
    ScopeKind,
    StaticCalibrationSource,
    preflight_manifest,
)
from cervical_imu_lab.estimation.corpus_comparison import (
    ComparisonEvidenceResolver,
    ReviewedStaticInterval,
    SharedFunctionalAxes,
)
from cervical_imu_lab.services.models import TrialRecord
from cervical_imu_lab.ui.imu_comparison_workspace import ImuComparisonWorkspace


class _Adapter:
    """Synthetic test receipts and execution; never reads or certifies user data."""

    def __init__(self):
        self.executed = []
        self.common_pipeline_sha256 = CommonPipelineSpec().common_pipeline_sha256

    def comparison_source_digests(self, trial_ids):
        return {f"trial:{trial_id}": "a" * 64 for trial_id in trial_ids}

    def comparison_code_identity(self):
        return "b" * 64

    def comparison_execution_adapter(self, **_kwargs):
        return self

    def validate_manifest(self, manifest):
        assert manifest.common_pipeline.common_pipeline_sha256 == self.common_pipeline_sha256

    def execute(self, attempt, cancel_event, progress):
        self.executed.append(attempt)
        return AttemptOutput({"test_only": np.asarray([1.0])}, valid_observation_count=1)


@pytest.fixture(params=[False, True], ids=["qt-roundtrip", "explicit-string-data"])
def workspace(qtbot, request):
    trials = (
        TrialRecord("E1_1", "E1", "E-to-F", 1.0, 100.0),
        TrialRecord("E1_3", "E1", "E-to-F", 1.0, 100.0),
        TrialRecord("E1_2", "E1", "F-to-E", 1.0, 100.0),
        TrialRecord("E2_1", "E2", "E-to-F", 1.0, 100.0),
    )
    tab = ImuComparisonWorkspace(adapter=_Adapter(), trials=trials)
    qtbot.addWidget(tab)
    if request.param:
        # Explicitly test platforms where QVariant has discarded StrEnum identity.
        for combo in (
            tab.scope_combo,
            tab.family_combo,
            tab.mode_combo,
            tab.static_combo,
            tab.axis_combo,
            tab.reconstruction_combo,
        ):
            for index in range(combo.count()):
                combo.setItemData(index, str(combo.itemData(index)))
        tab._refresh_scope_choices()
        tab._refresh_family_choices()
    yield tab
    tab.shutdown()


def _select(combo, value):
    index = combo.findData(str(value))
    assert index >= 0
    combo.setCurrentIndex(index)


def _test_evidence(tab):
    digest = "c" * 64
    shared = SharedFunctionalAxes(("S1",), np.asarray([[0.0, 1.0, 0.0]]), ("HELD_OUT_TEST",), "d" * 64)
    tab._resolver = ComparisonEvidenceResolver(
        reviewed_static={
            item.trial_id: ReviewedStaticInterval(item.trial_id, 0.0, 0.5, digest) for item in tab.trials
        },
        shared_axes={shared.evidence_sha256: shared},
    )
    tab._selected_axis_digest = shared.evidence_sha256
    tab._axis_trial_mapping = {item.trial_id: shared.evidence_sha256 for item in tab.trials}
    tab._refresh_family_choices()


def test_default_settings_lock_without_reviewed_files(workspace):
    tab = workspace
    assert tab.scope_detail_combo.currentData() == "E1_1"
    assert "Complete immutable corpus" not in tab.scope_detail_combo.currentText()
    assert not tab.scope_detail_combo.isEnabled()
    study = tab._effective_study()
    assert tab.family_combo.count() == 1
    assert tab.comparator_list.count() == len(study.variants)
    tab.lock_button.click()
    assert tab.preflight_label.text() == f"READY · {study.planned_attempt_count(1)} attempts"
    assert tab.run_button.isEnabled()
    manifest = tab._manifest
    assert manifest.scope.kind is ScopeKind.CURRENT_TRIAL
    assert manifest.scope.trial_ids == ("E1_1",)
    assert manifest.family is ComparisonFamily.FIXED_PARAMETER_GRID
    assert manifest.mode is ComparisonMode.SCIENTIFIC_COMPARABLE
    assert manifest.reference.static_calibration.source is StaticCalibrationSource.AUTOMATIC_QUIET_WINDOW
    assert manifest.reference.functional_axis.source is FunctionalAxisSource.SAME_TRIAL
    assert manifest.reference.reconstruction.mode is ReconstructionMode.ROBUST_SPATIAL
    assert len(manifest.manifest_sha256) == 64
    assert not tab._resolver.reviewed_static


@pytest.mark.parametrize(
    "family,count",
    [
        (ComparisonFamily.MATCHED_ORIENTATION, 3),
        (ComparisonFamily.OFFLINE_VQF_BIAS_POLICY, 1),
        (ComparisonFamily.STATIC_CALIBRATION, 1),
        (ComparisonFamily.FUNCTIONAL_AXIS, 2),
        (ComparisonFamily.RECONSTRUCTION, 1),
        (ComparisonFamily.FIXED_PARAMETER_GRID, 27),
        (ComparisonFamily.COMPOUND_EXPLORATORY, 1),
    ],
)
def test_retained_family_engine_builds_typed_serializable_manifest(workspace, family, count):
    tab = workspace
    _test_evidence(tab)
    # Legacy family constructors remain numerical APIs, not hidden UI choices.
    study = tab._effective_study(family)
    assert len(study.variants) == count
    sources, inventory = tab._sources_and_inventory(tab._scope().trial_ids, family)
    manifest = study.build_manifest(
        tab._scope(), sources, EvidenceDigest("comparison_code", tab.adapter.comparison_code_identity()),
    )
    readiness = preflight_manifest(manifest, inventory)
    assert readiness.ready, readiness.issues
    assert manifest.family is family
    assert len(manifest.comparators) == count
    assert len(manifest.manifest_sha256) == 64
    if family is ComparisonFamily.COMPOUND_EXPLORATORY:
        assert manifest.mode is ComparisonMode.COMPOUND_EXPLORATORY
    if family is ComparisonFamily.OFFLINE_VQF_BIAS_POLICY:
        assert manifest.reference.orientation is OrientationEstimator.OFFLINE_VQF
    if family is ComparisonFamily.FIXED_PARAMETER_GRID:
        assert len({item.grid_cell.cell_id for item in manifest.comparators}) == count


def test_scope_choices_and_changes_require_relocking(workspace):
    tab = workspace
    tab.lock_button.click()
    tab.set_active_trial("E1_2")
    assert tab._manifest is not None  # active-trial navigation cannot rewrite the frozen draft
    assert tab.scope_detail_combo.currentData() == "E1_1"
    tab.refresh_trials_button.click()
    assert tab._manifest is None
    assert tab.scope_detail_combo.currentData() == "E1_2"
    assert tab._scope().trial_ids == ("E1_2",)
    _select(tab.scope_combo, ScopeKind.SERIES_DIRECTION)
    assert tab.scope_detail_combo.isEnabled()
    assert tab._scope().trial_ids == ("E1_1", "E1_3")
    assert tab._scope().kind is ScopeKind.SERIES_DIRECTION
    tab.lock_button.click()
    tab.scope_detail_combo.setCurrentIndex(1)
    assert tab._manifest is None
    assert not tab.run_button.isEnabled()
    assert tab._scope().trial_ids == ("E1_2",)
    _select(tab.scope_combo, ScopeKind.COMPLETE_CORPUS)
    assert set(tab._scope().trial_ids) == {item.trial_id for item in tab.trials}
    assert not tab.scope_detail_combo.isEnabled()
    tab.lock_button.click()
    count = tab._effective_study().planned_attempt_count(len(tab.trials))
    assert tab.preflight_label.text() == f"READY · {count} attempts"


@pytest.mark.parametrize("selection", ["reviewed-common", "static-family", "shared-common", "axis-family"])
def test_real_evidence_requirements_are_not_bypassed(workspace, selection):
    tab = workspace
    if selection == "reviewed-common":
        _select(tab.static_combo, StaticCalibrationSource.INVESTIGATOR_REVIEWED)
    elif selection == "static-family":
        study = tab._effective_study(ComparisonFamily.STATIC_CALIBRATION)
        with pytest.raises(ValueError, match="reviewed|evidence"):
            study.build_manifest(tab._scope(), (), EvidenceDigest("comparison_code", "b" * 64))
        return
    elif selection == "shared-common":
        _select(tab.axis_combo, FunctionalAxisSource.HELD_OUT_SESSION_SHARED)
    else:
        study = tab._effective_study(ComparisonFamily.FUNCTIONAL_AXIS)
        with pytest.raises(ValueError, match="shared|evidence"):
            study.build_manifest(tab._scope(), (), EvidenceDigest("comparison_code", "b" * 64))
        return
    tab.lock_button.click()
    assert tab.preflight_label.text().startswith("NOT READY")
    assert "evidence" in tab.preflight_label.text().lower() or "review" in tab.preflight_label.text().lower()
    assert not tab.run_button.isEnabled()


def test_nominal_axis_and_discrete_choice_roundtrip_without_changing_grid_estimand(workspace):
    tab = workspace
    _select(tab.axis_combo, FunctionalAxisSource.DECLARED_NOMINAL)
    _select(tab.reconstruction_combo, ReconstructionMode.DISCRETE_FIXED_LINK)
    tab.lock_button.click()
    assert tab.run_button.isEnabled(), tab.preflight_label.text()
    reference = tab._manifest.reference
    assert reference.functional_axis.source is FunctionalAxisSource.DECLARED_NOMINAL
    # Parameter sensitivity always uses its declared robust reconstruction grid.
    assert reference.reconstruction.mode is ReconstructionMode.ROBUST_SPATIAL
    assert ReconstructionMode(tab.reconstruction_combo.currentData()) is ReconstructionMode.DISCRETE_FIXED_LINK
    legacy = tab._effective_study(ComparisonFamily.MATCHED_ORIENTATION)
    assert legacy.baseline.configuration.reconstruction.mode is ReconstructionMode.DISCRETE_FIXED_LINK


def test_incomplete_grid_selection_invalidates_locked_manifest(workspace):
    tab = workspace
    tab.lock_button.click()
    tab.comparator_list.item(0).setCheckState(Qt.CheckState.Unchecked)
    assert tab._manifest is None
    assert not tab.run_button.isEnabled()
    tab.lock_button.click()
    assert tab._manifest is None
    assert "requires all" in tab.preflight_label.text()
    tab.comparator_list.item(0).setCheckState(Qt.CheckState.Checked)
    tab.lock_button.click()
    assert len(tab._manifest.comparators) == len(tab._effective_study().variants)


def test_not_ready_preflight_does_not_enable_run(workspace, monkeypatch):
    tab = workspace
    monkeypatch.setattr(tab.adapter, "comparison_source_digests", lambda _trial_ids: {})
    tab.lock_button.click()
    assert tab._manifest is None
    assert "source changed" in tab.preflight_label.text()
    assert not tab.run_button.isEnabled()


def test_run_button_dispatches_exact_locked_configuration(workspace, qtbot, monkeypatch):
    tab = workspace
    failures = []
    monkeypatch.setattr(tab, "_on_failed", lambda *args: failures.append(args))
    tab.lock_button.click()
    manifest = tab._manifest
    with qtbot.waitSignal(tab.comparisonResultReady, timeout=5000):
        tab.run_button.click()
    qtbot.waitUntil(lambda: tab._thread is None, timeout=5000)
    assert not failures
    count = tab._effective_study().planned_attempt_count(1)
    assert len(tab.adapter.executed) == count
    assert all(item.trial_id == "E1_1" for item in tab.adapter.executed)
    assert all(item.manifest_sha256 == manifest.manifest_sha256 for item in tab.adapter.executed)
    assert tab._result.completed_count == count
    assert tab._result.failed_count == 0
