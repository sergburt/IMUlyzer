"""Independent invariant tests; synthetic retained output, no execution worker."""

from dataclasses import replace

import numpy as np
import pytest
from test_imu_comparison_dropdowns import _Adapter
from test_imu_comparison_figures import _configuration, _matched_dataset

from cervical_imu_lab.estimation.comparison_runner import AttemptStatus, comparison_result_identity_sha256
from cervical_imu_lab.estimation.comparison_specs import ComparisonFamily, OrientationEstimator
from cervical_imu_lab.services import methods_figures as methods_publication
from cervical_imu_lab.services.comparison_registry import (
    comparison_execution_key,
    comparison_execution_sha256,
    resolve_comparison_source,
)
from cervical_imu_lab.services.models import TrialRecord
from cervical_imu_lab.ui.imu_comparison_workspace import ImuComparisonWorkspace
from cervical_imu_lab.ui.methods_workspace import MethodsWorkspace
from cervical_imu_lab.ui.tabs import RunsTab


@pytest.fixture
def retained(qtbot, monkeypatch):
    result = _matched_dataset(_configuration(OrientationEstimator.OFFLINE_VQF_6D)).result
    adapter = _Adapter()
    monkeypatch.setattr(adapter, "comparison_execution_adapter",
                        lambda **_: pytest.fail("Read-only Methods interaction started execution"))
    comparison = ImuComparisonWorkspace(
        adapter=adapter,
        trials=tuple(TrialRecord(identity, "E1", "E-to-F", 5., 100.)
                     for identity in result.manifest.scope.trial_ids),
    )
    runs = RunsTab()
    methods = MethodsWorkspace(comparison, runs)
    qtbot.addWidget(methods)
    qtbot.addWidget(runs)
    comparison._manifest = result.manifest
    comparison._set_result(result.manifest.manifest_sha256, result)
    comparison.figure_combo.setCurrentIndex(comparison.figure_combo.findData("IMU-C8"))
    yield result, comparison, methods
    comparison.shutdown()


def _figure_request(methods):
    result, specification = methods.selected_figure_specification()
    return {
        "result": result, "figure_id": specification.figure_id,
        "comparators": specification.comparator_ids, "c2_unit": specification.c2_unit,
        "execution_sha256": specification.execution_sha256,
    }


def _spec(request):
    return methods_publication.specify(
        request["result"], request["figure_id"],
        comparator_ids=tuple(request["comparators"]), c2_unit=request["c2_unit"],
        execution_sha256=request.get("execution_sha256", comparison_execution_sha256(request["result"])),
    )


def test_edited_draft_never_relabels_or_replaces_retained_publication_source(retained):
    result, comparison, methods = retained
    original_identity = comparison_result_identity_sha256(result)
    original_manifest = result.manifest.to_dict()
    arrays = [(record, {key: value.copy() for key, value in record.output.arrays.items()})
              for record in result.records if record.output is not None]
    before = _figure_request(methods)
    before_spec = _spec(before)

    comparison.family_combo.setCurrentIndex(
        comparison.family_combo.findData(str(ComparisonFamily.RECONSTRUCTION)))
    comparison._invalidate_manifest()

    after = _figure_request(methods)
    assert comparison._manifest is None
    assert comparison._result is result
    assert before["result"] is after["result"] is result
    assert _spec(after) == before_spec
    assert result.manifest.to_dict() == original_manifest
    assert comparison_result_identity_sha256(result) == original_identity
    for record, originals in arrays:
        for key, expected in originals.items():
            np.testing.assert_array_equal(record.output.arrays[key], expected)


def test_display_changes_and_direct_export_match_without_execution(retained, tmp_path):
    result, comparison, methods = retained
    identity = comparison_result_identity_sha256(result)
    comparison.family_combo.setCurrentIndex(
        comparison.family_combo.findData(str(ComparisonFamily.RECONSTRUCTION)))
    comparison.figure_combo.setCurrentIndex(comparison.figure_combo.findData("IMU-C9"))
    comparison.toggle_setup_button.click()
    comparison.toggle_setup_button.click()
    methods.open_view("saved_runs")
    methods.open_view("smoothing")
    methods.open_view("comparison")
    request = _figure_request(methods)
    selected, specification = methods.selected_figure_specification()
    assert selected is result
    assert specification == _spec(request)
    receipt = methods.export_figure(directory=tmp_path)
    assert receipt.specification_sha256 == specification.sha256
    assert comparison_result_identity_sha256(result) == identity
    assert comparison._worker is None


@pytest.mark.parametrize("figure_id", ["IMU-C1", "IMU-C8", "IMU-C9"])
def test_cached_execution_export_never_substitutes_scientifically_equal_receipt(retained, figure_id):
    original, comparison, methods = retained
    cached = replace(original, runtime_seconds=0.037,
                     records=tuple(replace(record, status=AttemptStatus.CACHED, runtime_seconds=0.001,
                                           message="Exact cache receipt") for record in original.records))
    assert comparison_result_identity_sha256(cached) == comparison_result_identity_sha256(original)
    expected = methods_publication.specify(cached, figure_id,
                                           execution_sha256=comparison_execution_sha256(cached))
    assert expected.figure_data_sha256 != methods_publication.specify(original, figure_id).figure_data_sha256
    comparison._set_result(cached.manifest.manifest_sha256, cached)
    visible_index = comparison.figure_combo.findData(figure_id)
    if visible_index >= 0:
        comparison.figure_combo.setCurrentIndex(visible_index)
    for entries in ((original, cached), (cached, original)):
        comparison.set_result_choices({comparison_execution_key(item): item for item in entries})
        selected, specification = methods.selected_figure_specification()
        assert selected is cached
        visible_expected = methods_publication.specify(cached, comparison.figure_combo.currentData(),
            execution_sha256=comparison_execution_sha256(cached))
        assert specification == visible_expected
        assert methods_publication.validated_data(cached, expected).sha256 == expected.figure_data_sha256
        assert comparison.capture_methods_state()["displayed_result_id"] == comparison_execution_key(cached)


def test_direct_receipt_selection_and_missing_receipt_never_fall_back(retained):
    original, comparison, methods = retained
    cached = replace(original, runtime_seconds=0.037,
                     records=tuple(replace(record, status=AttemptStatus.CACHED, runtime_seconds=0.001)
                                   for record in original.records))
    key = comparison_execution_key(cached)
    comparison.set_result_choices({comparison_execution_key(item): item for item in (original, cached)})
    comparison.executed_result_combo.setCurrentIndex(comparison.executed_result_combo.findData(key))
    selected, specification = methods.selected_figure_specification()
    assert selected is cached
    assert specification.execution_sha256 == comparison_execution_sha256(cached)
    comparison._result = None
    comparison._unavailable_result_id = key
    comparison.set_result_choices({comparison_execution_key(original): original})
    assert comparison._result is None
    assert comparison.executed_result_combo.currentData() == key
    assert "Unavailable" in comparison.executed_result_combo.currentText()
    assert comparison.capture_methods_state()["displayed_result_id"] == key
    with pytest.raises(ValueError, match="Load or execute"):
        methods.selected_figure_specification()


def test_optional_receipt_preserves_legacy_payload_and_never_accepts_scientific_only_fallback():
    original = _matched_dataset(_configuration(OrientationEstimator.OFFLINE_VQF_6D)).result
    timed = replace(original, runtime_seconds=99.0)
    legacy = methods_publication.specify(original, "IMU-C8")
    assert legacy.schema == "cervical_imu_lab.methods_publication.v1"
    assert legacy.execution_sha256 is None
    assert "execution_sha256" not in legacy.canonical_payload()
    # Frozen original v1 canonical field set and synthetic C8 result. The new
    # optional receipt must not change historical default specification hashes.
    assert legacy.sha256 == "694f60db26302949ac3d7aa246d40023f259a03ea2fe524bb1abe6babebb4624"
    explicit_default = methods_publication.specify(original, "IMU-C8", execution_sha256=None)
    assert explicit_default.sha256 == legacy.sha256
    receipt = methods_publication.specify(original, "IMU-C8",
                                         execution_sha256=comparison_execution_sha256(original))
    assert receipt.schema == "cervical_imu_lab.methods_publication.v2"
    assert receipt.figure_data_sha256 == legacy.figure_data_sha256
    with pytest.raises(ValueError, match="execution receipt"):
        methods_publication.validated_data(timed, receipt)
    registry = {comparison_execution_key(timed): timed}
    assert resolve_comparison_source(registry, original.manifest.run_id,
                                     comparison_result_identity_sha256(original)) is timed
    assert resolve_comparison_source(
        registry, original.manifest.run_id, comparison_result_identity_sha256(original),
        execution_sha256=comparison_execution_sha256(original),
    ) is None


def test_scientifically_equal_receipts_require_explicit_methods_selection(retained):
    original, comparison, methods = retained
    timed = replace(original, runtime_seconds=123.0)
    comparison._result = None
    comparison.set_result_choices({comparison_execution_key(item): item for item in (timed, original)})
    assert comparison._result is None
    with pytest.raises(ValueError, match="Load or execute"):
        methods.selected_figure_specification()
    comparison.executed_result_combo.setCurrentIndex(
        comparison.executed_result_combo.findData(comparison_execution_key(original)))
    selected, specification = methods.selected_figure_specification()
    assert selected is original
    assert specification.execution_sha256 == comparison_execution_sha256(original)
