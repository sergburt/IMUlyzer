from dataclasses import replace

import numpy as np
import pytest
from scientific_attempt_fixtures import _result

from cervical_imu_lab.estimation.comparison_figure_data import (
    AttemptFigureState,
    _pair,
    adapt_comparison_run_result,
)
from cervical_imu_lab.estimation.scientific_array_contract import (
    LEGACY_OUTPUT_SCHEMA,
    OUTPUT_SCHEMA,
    validate_scientific_array_contract,
)


@pytest.mark.parametrize("helper", ["scientific_array_contract.py", "geometry_policy.py"])
def test_shared_calculation_helper_changes_invalidate_methods_code_identity(monkeypatch, helper):
    from pathlib import Path

    from cervical_imu_lab.core_adapter import CorpusWorkbenchAdapter

    adapter = CorpusWorkbenchAdapter.__new__(CorpusWorkbenchAdapter)
    before = adapter.comparison_code_identity()
    original = Path.read_bytes

    def changed(path):
        payload = original(path)
        return payload + b"\n# test-only changed calculation policy" if path.name == helper else payload

    monkeypatch.setattr(Path, "read_bytes", changed)
    assert adapter.comparison_code_identity() != before


def transform(result, change):
    records = []
    for record in result.records:
        arrays = dict(record.output.arrays)
        metadata = dict(record.output.metadata)
        metadata["units"] = dict(metadata["units"])
        change(record, arrays, metadata)
        records.append(replace(record, output=replace(record.output, arrays=arrays, metadata=metadata)))
    return replace(result, records=tuple(records))


@pytest.mark.parametrize("legacy", [False, True])
def test_saved_video_times_are_supported_without_rewriting_inputs(legacy):
    def change(record, arrays, metadata):
        if legacy:
            metadata["schema"] = LEGACY_OUTPUT_SCHEMA
            arrays.pop("reconstructed_tangent_change_deg")
            metadata["units"].pop("reconstructed_tangent_change_deg")
        arrays["mapped_video_time_s"] = arrays["time_s"] + 7.5
        metadata["units"]["mapped_video_time_s"] = "s"
        metadata["trial_video_alignment"] = {"segment_start_s": 7.5}

    result = transform(_result(), change)
    hashes = [record.output.output_sha256 for record in result.records]
    for record in result.records:
        assert validate_scientific_array_contract(record.output.metadata, record.output.arrays) == (
            LEGACY_OUTPUT_SCHEMA if legacy else OUTPUT_SCHEMA
        )
    dataset = adapt_comparison_run_result(result)
    assert all(item.usable for item in dataset.attempts)
    assert [record.output.output_sha256 for record in result.records] == hashes
    if legacy:
        assert "reconstructed_tangent_change_deg" not in result.records[0].output.arrays
        np.testing.assert_array_equal(dataset.attempts[0].data.functional_orientation_deg,
                                      result.records[0].output.arrays["functional_orientation_deg"])


def test_geometry_may_differ_between_trials_but_not_between_methods_within_trial():
    result = transform(
        _result(),
        lambda record, arrays, metadata: metadata.update(
            geometry_sha256=("a" if record.attempt.trial_id == "E1_1" else "b") * 64
        ),
    )
    dataset = adapt_comparison_run_result(result)
    comparator = result.manifest.comparators[0]
    expected = {"E1_1": "a" * 64, "E1_2": "b" * 64}
    for trial, digest in expected.items():
        paired = _pair(dataset, trial, comparator)
        assert paired.state is AttemptFigureState.COMPLETED
        assert paired.reference.data.metadata["geometry_sha256"] == digest
    incompatible = transform(
        result,
        lambda record, arrays, metadata: (
            metadata.update(geometry_sha256="c" * 64) if record.attempt.role == "comparator" else None
        ),
    )
    paired = _pair(adapt_comparison_run_result(incompatible), "E1_1", comparator)
    assert paired.state is AttemptFigureState.UNAVAILABLE
    assert "geometry_sha256" in paired.reason


def test_reconstructed_and_unsmoothed_diagnostics_remain_distinct():
    def change(record, arrays, metadata):
        arrays["reconstructed_tangent_change_deg"] = arrays["functional_orientation_deg"] + 2.0

    result = transform(_result(), change)
    dataset = adapt_comparison_run_result(result)
    arrays = result.records[0].output.arrays
    assert validate_scientific_array_contract(result.records[0].output.metadata, arrays) == OUTPUT_SCHEMA
    np.testing.assert_allclose(
        arrays["reconstructed_tangent_change_deg"],
        arrays["functional_orientation_deg"] + 2.0,
    )
    np.testing.assert_allclose(
        dataset.attempts[0].data.functional_orientation_deg,
        arrays["functional_orientation_deg"],
    )


@pytest.mark.parametrize("defect", ["shape", "duration", "nonfinite", "unit", "orphan_unit", "alignment"])
def test_optional_video_time_is_not_a_permissive_schema_escape(defect):
    output = _result().records[0].output
    arrays = dict(output.arrays)
    metadata = dict(output.metadata)
    metadata["units"] = {**metadata["units"], "mapped_video_time_s": "s"}
    arrays["mapped_video_time_s"] = arrays["time_s"] + 7.0
    if defect == "shape":
        arrays["mapped_video_time_s"] = arrays["mapped_video_time_s"][:-1]
    if defect == "duration":
        arrays["mapped_video_time_s"] = arrays["time_s"] * 2 + 7
    if defect == "nonfinite":
        arrays["mapped_video_time_s"] = arrays["time_s"] * np.nan
    if defect == "unit":
        metadata["units"]["mapped_video_time_s"] = "ms"
    if defect == "orphan_unit":
        arrays.pop("mapped_video_time_s")
    if defect == "alignment":
        metadata["trial_video_alignment"] = {"segment_start_s": 10.0}
    with pytest.raises(ValueError):
        validate_scientific_array_contract(metadata, arrays)


@pytest.mark.parametrize("legacy", [False, True])
def test_native_figure_validator_accepts_optional_timing_for_both_versions(legacy):
    from test_imu_comparison_figures import _configuration, _manifest
    from test_imu_comparison_figures import _result as native_result

    from cervical_imu_lab.estimation.comparison_figure_data import adapt_comparison_run_result
    from cervical_imu_lab.estimation.comparison_specs import OrientationEstimator

    reference = _configuration(OrientationEstimator.CAUSAL_VQF_6D)
    comparator = _configuration(OrientationEstimator.COMPLEMENTARY_6D)
    result = native_result(_manifest(reference, (comparator,)))

    def change(record, arrays, metadata):
        arrays["mapped_video_time_s"] = arrays["time_s"] + 4
        metadata["units"] = {**metadata["units"], "mapped_video_time_s": "s"}
        if not legacy:
            metadata["schema"] = OUTPUT_SCHEMA
            arrays["reconstructed_tangent_change_deg"] = arrays["functional_orientation_deg"].copy()
            metadata["units"]["reconstructed_tangent_change_deg"] = "deg"

    dataset = adapt_comparison_run_result(transform(result, change))
    assert all(item.data is not None for item in dataset.attempts)
