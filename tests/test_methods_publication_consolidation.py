"""Preserved Methods scientific figure contracts and exact exports."""

import json
from hashlib import sha256

import pytest
from test_imu_comparison_figures import (
    TRIALS,
    _configuration,
    _grid_dataset,
    _manifest,
    _matched_dataset,
    _result,
)

from cervical_imu_lab.estimation.comparison_runner import AttemptStatus
from cervical_imu_lab.estimation.comparison_specs import OrientationEstimator
from cervical_imu_lab.services import methods_figures as service
from cervical_imu_lab.services.scientific_figures import PublicationExportMode


@pytest.fixture
def comparison():
    return _matched_dataset(_configuration(OrientationEstimator.OFFLINE_VQF_6D)).result


def test_methods_partial_results_remain_partial_and_source_bound(comparison):
    reference = _configuration(OrientationEstimator.CAUSAL_VQF_6D)
    offline = _configuration(OrientationEstimator.OFFLINE_VQF_6D)
    result = _result(
        _manifest(reference, (offline,)),
        statuses={
            (TRIALS[0], offline.configuration_sha256): AttemptStatus.FAILED,
            (TRIALS[1], offline.configuration_sha256): AttemptStatus.NOT_ATTEMPTED_CANCELLED,
        },
    )
    spec = service.specify(result, "IMU-C8")
    payload = json.dumps(service.validated_data(result, spec).to_dict())
    assert "failed" in payload and "cancelled" in payload
    with pytest.raises(ValueError, match="source changed"):
        service.validated_data(comparison, spec)
    with pytest.raises(PermissionError, match="diagnostic"):
        service.export(result, spec, "must-not-be-created", mode=PublicationExportMode.CLEAN)


def test_methods_grid_preserves_full_27_cells():
    result = _grid_dataset().result
    for figure_id in ("IMU-C3", "IMU-C4"):
        spec = service.specify(result, figure_id)
        assert len(spec.comparator_ids) == 27
        assert service.validated_data(result, spec).sha256 == spec.figure_data_sha256


def test_methods_export_records_same_data_and_verifiable_files(tmp_path, comparison):
    spec = service.specify(comparison, "IMU-C8")
    receipt = service.export(comparison, spec, tmp_path)
    paths = {item.name: item for item in receipt.files}
    exported = json.loads(paths["figure_data.json"].read_text(encoding="utf-8"))
    assert exported == service.validated_data(comparison, spec).to_dict()
    assert json.loads(paths["specification.json"].read_text(encoding="utf-8")) == spec.canonical_payload()
    sums = json.loads(paths["SHA256SUMS.json"].read_text(encoding="utf-8"))
    assert all(sha256(paths[name].read_bytes()).hexdigest() == digest for name, digest in sums.items())
