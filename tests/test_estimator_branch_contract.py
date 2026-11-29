"""Independent persistence/identity guards for Processing estimator children."""

from dataclasses import replace
from datetime import UTC, datetime
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from cervical_imu_lab.services.estimator_branches import (
    branch_result,
    iter_estimator_branches,
    pack_estimator_branches,
    primary_branch_id,
)
from cervical_imu_lab.services.models import EvidenceTier, RunMode, RunResult
from cervical_imu_lab.services.run_result_bundle import (
    export_run_result_bundle,
    load_run_result_bundle,
    run_result_semantic_sha256,
)


def _branch(method="vqf", offset=0.0):
    time = np.linspace(0.0, 1.0, 5)
    positions = np.zeros((5, 2, 3))
    positions[:, 1, 0] = time + offset
    return RunResult(
        generation_id=3, run_id="RUN-PARENT", mode=RunMode.COMMITTED,
        evidence_tier=EvidenceTier.EXPLORATORY,
        algorithm_name=method, algorithm_version="test-version",
        frame="S8-relative physiological", position_unit="mm", angle_unit="deg",
        time_s=time, positions=positions,
        orientations_deg=np.column_stack((time, time + offset)),
        signal_series={"angle": time + offset}, trial_series={"E1_1": time + offset},
        metrics={"branch_metric": offset},
        diagnostics={"active_trial": "E1_1", "per_trial_summary": {"E1_1": {"test": offset}}},
        parameters={"orientation_method": method, "spatial_smoothness": 0.2},
        context={"branch_setting": method},
        arrays={"trial_native_time::E1_1": time, "baseline_positions_mm": positions.copy()},
        source_hashes={"E1_1": "a" * 64}, warnings=(f"{method} warning",),
        completed_at=datetime(2026, 9, 13, tzinfo=UTC),
    )


def test_pack_keeps_primary_and_restores_each_child_without_substitution():
    primary, comparison = _branch(), _branch("gyro_only", 7.0)
    original_keys = set(primary.arrays)
    packed = pack_estimator_branches("causal_vqf", {"causal_vqf": primary, "gyro_only": comparison},
                                     {"offline_vqf": "dependency unavailable"})
    assert primary_branch_id(packed) == "causal_vqf"
    assert set(iter_estimator_branches(packed)) == {"causal_vqf", "gyro_only"}
    assert set(primary.arrays) == original_keys
    np.testing.assert_array_equal(packed.positions, primary.positions)
    child = branch_result(packed, "gyro_only")
    assert child.run_id == packed.run_id
    assert child.context["estimator_branch_id"] == "gyro_only"
    assert child.context["parent_run_id"] == packed.run_id
    assert child.metrics == comparison.metrics
    assert child.diagnostics == comparison.diagnostics
    assert child.parameters == comparison.parameters
    np.testing.assert_array_equal(child.positions, comparison.positions)
    np.testing.assert_array_equal(child.arrays["baseline_positions_mm"], comparison.positions)
    assert any("OfflineVQF failed" in warning for warning in packed.warnings)
    with pytest.raises(ValueError, match="unavailable"):
        branch_result(packed, "offline_vqf")


def test_missing_primary_never_substitutes_a_successful_comparator():
    with pytest.raises(ValueError, match="primary estimator must succeed"):
        pack_estimator_branches("causal_vqf", {"gyro_only": _branch("gyro_only")})


@pytest.mark.parametrize("changed", [
    {"source_hashes": {"E1_1": "b" * 64}},
    {"trial_series": {"E2_1": np.linspace(0.0, 1.0, 5)}},
])
def test_pack_rejects_other_sources_or_trial_scope(changed):
    with pytest.raises(ValueError, match="source and trial scope"):
        pack_estimator_branches("causal_vqf", {
            "causal_vqf": _branch(), "gyro_only": replace(_branch("gyro_only"), **changed),
        })


def test_branch_bundle_roundtrip_preserves_gaps_and_branch_configuration(tmp_path):
    comparison = _branch("gyro_only", 2.0)
    positions = comparison.positions.copy()
    positions[2] = np.nan
    comparison = replace(comparison, positions=positions,
                         algorithm_version="distinct-comparator-version")
    packed = pack_estimator_branches("causal_vqf", {"causal_vqf": _branch(), "gyro_only": comparison})
    restored = load_run_result_bundle(export_run_result_bundle(packed, tmp_path / "branches.zip"))
    assert run_result_semantic_sha256(restored) == run_result_semantic_sha256(packed)
    child = branch_result(restored, "gyro_only")
    assert child.algorithm_version == comparison.algorithm_version
    np.testing.assert_equal(child.positions, positions)
    assert child.parameters == comparison.parameters
    assert np.isnan(child.positions[2]).all()


def test_child_content_and_primary_choice_participate_in_parent_identity():
    branches = {"causal_vqf": _branch(), "gyro_only": _branch("gyro_only", 2.0)}
    original = pack_estimator_branches("causal_vqf", branches)
    changed = pack_estimator_branches("causal_vqf", {**branches, "gyro_only": _branch("gyro_only", 3.0)})
    other_primary = pack_estimator_branches("gyro_only", branches)
    assert len({run_result_semantic_sha256(value) for value in (original, changed, other_primary)}) == 3


def test_legacy_result_has_only_its_actual_estimator():
    legacy = _branch("fallback")
    assert tuple(iter_estimator_branches(legacy)) == ("complementary",)
    with pytest.raises(ValueError, match="unavailable"):
        branch_result(legacy, "offline_vqf")


def test_legacy_auto_fallback_is_not_relabelled_as_causal_vqf():
    legacy = replace(_branch("auto"), diagnostics={
        "per_trial_summary": {"E1_1": {
            "orientation_method": "six_axis_complementary_so3",
            "orientation_fallback_used": True,
        }},
    })
    assert primary_branch_id(legacy) == "complementary"


def test_failed_and_successful_branch_id_cannot_overlap():
    with pytest.raises(ValueError):
        pack_estimator_branches("causal_vqf", {"causal_vqf": _branch()}, {"causal_vqf": "failed"})


@pytest.mark.parametrize("changed", [{"frame": "world"}, {"position_unit": "m"}, {"angle_unit": "rad"}])
def test_branch_comparisons_require_matching_physical_conventions(changed):
    with pytest.raises(ValueError):
        pack_estimator_branches("causal_vqf", {
            "causal_vqf": _branch(), "gyro_only": replace(_branch("gyro_only"), **changed),
        })


def test_shared_axis_and_calibration_evidence_is_verified_and_hashed():
    evidence = {"E1_1": {"sensor_ids": ["S1", "S8"],
                           "axes_sensor_frame": [[0, 1, 0], [0, 1, 0]],
                           "calibration_window_s": [0.0, 0.5]}}
    primary = replace(_branch(), context={"trial_processing_evidence": evidence})
    comparator = replace(_branch("gyro_only"), context={"trial_processing_evidence": evidence})
    packed = pack_estimator_branches("causal_vqf", {"causal_vqf": primary, "gyro_only": comparator})
    manifest = packed.diagnostics["estimator_branches"]
    assert manifest["axes_policy"] == "automatic_per_trial_shared"
    assert len(manifest["shared_processing_sha256"]) == 64
    for changed in ({"axes_sensor_frame": [[1, 0, 0], [0, 1, 0]]},
                    {"calibration_window_s": [0.0, 0.8]}):
        altered = {"E1_1": {**evidence["E1_1"], **changed}}
        with pytest.raises(ValueError, match="exact calibration and functional axes"):
            pack_estimator_branches("causal_vqf", {
                "causal_vqf": primary,
                "gyro_only": replace(comparator, context={"trial_processing_evidence": altered}),
            })


def test_old_result_without_axis_evidence_does_not_claim_verified_shared_axes():
    packed = pack_estimator_branches("causal_vqf", {"causal_vqf": _branch()})
    assert packed.diagnostics["estimator_branches"]["axes_policy"] == "not_recorded_legacy"
    assert packed.diagnostics["estimator_branches"]["shared_processing_sha256"] is None


def _processing_request(primary="causal_vqf", selected=("causal_vqf", "gyro_only")):
    from cervical_imu_lab.services.models import RunRequest

    return RunRequest(3, RunMode.COMMITTED, {}, ("E1_1",), "E1_1", context={
        "processing_estimators": {"primary": primary, "selected": list(selected)},
    })


def test_processing_executes_primary_first_and_uses_strict_causal_selection(monkeypatch):
    from cervical_imu_lab.core_adapter import CorpusWorkbenchAdapter

    adapter = object.__new__(CorpusWorkbenchAdapter)
    executed = []
    adapter._entries = {"E1_1": {"series_id": "E1", "movement": {"direction_label": "extension_to_flexion"}}}

    def compute_single(request, _cancel, _progress):
        executed.append(request.parameters["orientation_method"])
        return _branch(request.parameters["orientation_method"])

    monkeypatch.setattr(adapter, "_compute_single", compute_single)
    result = adapter.compute(_processing_request(selected=("gyro_only", "causal_vqf")), Event(),
                             lambda *_: None)
    assert executed == ["vqf", "gyro_only"]  # "auto" could substitute another estimator.
    assert primary_branch_id(result) == "causal_vqf"


def test_processing_secondary_failure_is_visible_without_primary_substitution(monkeypatch):
    from cervical_imu_lab.core_adapter import CorpusWorkbenchAdapter

    adapter = object.__new__(CorpusWorkbenchAdapter)

    def compute_single(request, _cancel, _progress):
        method = request.parameters["orientation_method"]
        if method == "offline_vqf":
            raise ImportError("test missing dependency")
        return _branch(method)

    adapter._entries = {"E1_1": {"series_id": "E1", "movement": {"direction_label": "extension_to_flexion"}}}
    monkeypatch.setattr(adapter, "_compute_single", compute_single)
    result = adapter.compute(_processing_request(selected=("causal_vqf", "offline_vqf")), Event(),
                             lambda *_: None)
    assert tuple(iter_estimator_branches(result)) == ("causal_vqf",)
    assert "test missing dependency" in result.diagnostics["estimator_branches"]["failures"]["offline_vqf"]


def test_processing_failed_primary_aborts_before_other_estimators(monkeypatch):
    from cervical_imu_lab.core_adapter import CorpusWorkbenchAdapter

    adapter = object.__new__(CorpusWorkbenchAdapter)
    executed = []

    def compute_single(request, _cancel, _progress):
        executed.append(request.parameters["orientation_method"])
        raise RuntimeError("primary failure")

    adapter._entries = {"E1_1": {"series_id": "E1", "movement": {"direction_label": "extension_to_flexion"}}}
    monkeypatch.setattr(adapter, "_compute_single", compute_single)
    with pytest.raises(RuntimeError, match="primary failure"):
        adapter.compute(_processing_request(), Event(), lambda *_: None)
    assert executed == ["vqf"]


def test_processing_cancellation_does_not_become_a_failed_comparator(monkeypatch):
    from cervical_imu_lab.core_adapter import CorpusWorkbenchAdapter
    from cervical_imu_lab.services import ComputationCancelled

    adapter = object.__new__(CorpusWorkbenchAdapter)
    cancel = Event()
    adapter._entries = {"E1_1": {"series_id": "E1", "movement": {"direction_label": "extension_to_flexion"}}}
    executed = []

    def compute_single(request, _cancel, _progress):
        executed.append(request.parameters["orientation_method"])
        cancel.set()
        return _branch(request.parameters["orientation_method"])

    monkeypatch.setattr(adapter, "_compute_single", compute_single)
    with pytest.raises(ComputationCancelled):
        adapter.compute(_processing_request(), cancel, lambda *_: None)
    assert executed == ["vqf"]


@pytest.fixture
def qt_app():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


def test_multiselect_indicator_label_and_keyboard_toggle_exactly_once(qt_app):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtTest import QTest

    from cervical_imu_lab.ui.processing_estimators import EstimatorMultiSelect

    widget = EstimatorMultiSelect()
    try:
        widget.resize(350, 35)
        widget.show()
        qt_app.processEvents()
        widget.showPopup()
        qt_app.processEvents()
        index = widget.model().index(1, 0)
        rect = widget.view().visualRect(index)
        QTest.mouseClick(widget.view().viewport(), Qt.MouseButton.LeftButton,
                         pos=QPoint(rect.left() + 8, rect.center().y()))
        assert widget.checked_data() == ("causal_vqf", "offline_vqf")
        QTest.mouseClick(widget.view().viewport(), Qt.MouseButton.LeftButton,
                         pos=QPoint(rect.left() + 90, rect.center().y()))
        assert widget.checked_data() == ("causal_vqf",)
        widget.view().setCurrentIndex(index)
        QTest.keyClick(widget.view(), Qt.Key.Key_Space)
        assert widget.checked_data() == ("causal_vqf", "offline_vqf")
        assert widget.lineEdit().text() == "2 of 4 estimators selected"
    finally:
        widget.hidePopup()
        widget.close()


def test_processing_selection_restores_all_checks_and_primary_in_new_controls(qt_app):
    from cervical_imu_lab.ui.processing_estimators import ProcessingEstimatorControls
    from cervical_imu_lab.ui.session_widget_state import capture_controls, restore_controls

    original = ProcessingEstimatorControls()
    restored = ProcessingEstimatorControls()
    try:
        original.selected._toggle(original.selected.model().index(1, 0))
        original.selected._toggle(original.selected.model().index(3, 0))
        original.primary.setCurrentIndex(original.primary.findData("offline_vqf"))
        snapshot = capture_controls(original)
        warnings = restore_controls(restored, snapshot)
        assert warnings == []
        assert restored.run_context() == original.run_context()
        assert restored.selected.lineEdit().text() == "3 of 4 estimators selected"
    finally:
        original.close()
        restored.close()


def test_processing_controls_reject_empty_or_unselected_primary(qt_app):
    from cervical_imu_lab.ui.processing_estimators import ProcessingEstimatorControls

    controls = ProcessingEstimatorControls()
    try:
        controls.primary.setCurrentIndex(controls.primary.findData("offline_vqf"))
        with pytest.raises(ValueError, match="chosen primary"):
            controls.run_context()
        controls.primary.setCurrentIndex(controls.primary.findData("causal_vqf"))
        controls.selected._toggle(controls.selected.model().index(0, 0))
        with pytest.raises(ValueError, match="at least one"):
            controls.run_context()
    finally:
        controls.close()


def _mask_fixture(valid):
    from cervical_imu_lab.core_adapter import CorpusWorkbenchAdapter

    adapter = object.__new__(CorpusWorkbenchAdapter)
    adapter._entries = {"E1_1": {"movement": {"direction_label": "extension_to_flexion"}}}
    result = _branch()
    result = replace(result, metrics={"repeatability_rms_deg": 1.0, "peak_external_angle_deg": 5.0},
                     arrays={**result.arrays,
                             "curvature_rad_per_mm": np.ones((5, 2)),
                             "position_std_mm": np.ones((5, 2, 3)),
                             "orientation_quaternion_wxyz": np.ones((5, 2, 4)),
                             "trial_native_positions_mm::E1_1": result.positions,
                             "trial_native_signal::E1_1::angle": np.arange(5.0),
                             "trial_phase_positions_mm::E1_1": result.positions,
                             "trial_endpoint_positions_mm::E1_1": result.positions[[0, -1]],
                             "pairwise_repeatability_rms_deg": np.zeros((1, 1)),
                             })
    analysis = SimpleNamespace(
        orientation=SimpleNamespace(valid_mask=np.tile(np.asarray(valid)[:, None], (1, 2)),
                                    time_s=result.time_s),
        spline_curve=SimpleNamespace(diagnostics={"curve_reference_index": 0}),
    )
    return adapter, result, analysis


def test_invalid_orientation_tail_never_leaks_through_branch_renderer_inputs():
    adapter, result, analysis = _mask_fixture([True, True, True, False, False])
    masked = adapter._mask_branch_validity(result, {"E1_1": analysis}, "E1_1")
    assert np.isnan(masked.positions[3:]).all()
    assert np.isnan(masked.orientations_deg[3:]).all()
    assert np.isnan(masked.signal_series["angle"][3:]).all()
    assert np.isnan(masked.trial_series["E1_1"][3:]).all()
    for key in ("baseline_positions_mm", "trial_native_positions_mm::E1_1",
                "trial_phase_positions_mm::E1_1", "orientation_quaternion_wxyz",
                "trial_native_signal::E1_1::angle"):
        assert np.isnan(masked.arrays[key][3:]).all(), key
    assert np.isfinite(masked.arrays["trial_endpoint_positions_mm::E1_1"][0]).all()
    assert np.isnan(masked.arrays["trial_endpoint_positions_mm::E1_1"][1]).all()
    assert np.isnan(masked.metrics["repeatability_rms_deg"])
    assert np.isnan(masked.metrics["peak_external_angle_deg"])
    assert np.isnan(masked.arrays["pairwise_repeatability_rms_deg"]).all()
    assert any("remain gaps" in item for item in masked.warnings)
    np.testing.assert_array_equal(masked.arrays["trial_native_time::E1_1"], result.time_s)


def test_invalid_reconstruction_reference_is_rejected_not_filled():
    adapter, result, analysis = _mask_fixture([False, True, True, True, True])
    with pytest.raises(ValueError, match="reference is outside valid"):
        adapter._mask_branch_validity(result, {"E1_1": analysis}, "E1_1")
