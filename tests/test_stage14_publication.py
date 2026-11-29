from __future__ import annotations

import json
from dataclasses import replace
from threading import Event

import numpy as np
import pytest

from cervical_imu_lab.services import (
    DemoWorkbenchAdapter,
    RunMode,
    RunRequest,
)
from cervical_imu_lab.services.scientific_figures import (
    APPROVED_DESIGNATIONS,
    APPROVED_EVIDENCE_CLASSES,
    APPROVED_INDEPENDENCE_DECLARATIONS,
    APPROVED_VIDEO_ROLES,
    CLEAN_INFERENTIAL_UNIT,
    REQUIRED_CLEAN_LIMITATIONS,
    PublicationExportMode,
    ScientificFigureService,
)


def _demo_result():
    adapter = DemoWorkbenchAdapter()
    trials = tuple(trial.trial_id for trial in adapter.trial_records())
    request = RunRequest(
        generation_id=1,
        mode=RunMode.COMMITTED,
        parameters={spec.key: spec.default for spec in adapter.parameter_specs()},
        selected_trials=trials,
        active_trial=trials[0],
    )
    return adapter.compute(request, Event(), lambda *_args: None)


def _specification(service, result, capstone=None, figure_id="external_angle_overlay_total"):
    return service.build_specification(
        figure_id=figure_id,
        result=result,
        capstone=capstone,
        video_role=APPROVED_VIDEO_ROLES[0],
        evidence_class=APPROVED_EVIDENCE_CLASSES[0],
        independence=APPROVED_INDEPENDENCE_DECLARATIONS[0],
        inferential_unit=CLEAN_INFERENTIAL_UNIT,
        designation=APPROVED_DESIGNATIONS[0],
        limitations=REQUIRED_CLEAN_LIMITATIONS,
    )


def test_specification_binds_result_data_and_diagnostic_export_is_atomic(tmp_path) -> None:
    service = ScientificFigureService()
    result = _demo_result()
    first = _specification(service, result)
    changed_positions = np.array(result.positions, copy=True)
    changed_positions[0, 0, 0] += 0.125
    altered = replace(result, positions=changed_positions)
    second = _specification(service, altered)
    assert first.result_sha256 != second.result_sha256
    assert first.sha256 != second.sha256

    receipt = service.export_figure_bundle(
        result,
        first,
        tmp_path,
        mode=PublicationExportMode.DIAGNOSTIC,
        formats=("png", "svg", "pdf"),
    )
    assert receipt.directory.is_dir()
    assert len(receipt.files) == 6
    assert all(path.parent == receipt.directory for path in receipt.files)
    manifest_path = next(path for path in receipt.files if path.name.endswith("_manifest.json"))
    manifest = json.loads(manifest_path.read_text())
    assert manifest["diagnostic_label_required"] is True
    assert manifest["gate_status"] == "inconclusive"
    assert manifest["figure_data_sha256"] == first.figure_data_sha256

    with pytest.raises(FileExistsError, match="will not be overwritten"):
        service.export_figure_bundle(
            result,
            first,
            tmp_path,
            mode=PublicationExportMode.DIAGNOSTIC,
            formats=("png",),
        )


def test_scientific_contract_rejects_empty_limitations_and_unapproved_values() -> None:
    service = ScientificFigureService()
    result = _demo_result()
    with pytest.raises(ValueError, match="limitation"):
        service.build_specification(
            figure_id="trial_angle_rmse",
            result=result,
            capstone=None,
            video_role=APPROVED_VIDEO_ROLES[0],
            evidence_class=APPROVED_EVIDENCE_CLASSES[0],
            independence=APPROVED_INDEPENDENCE_DECLARATIONS[0],
            inferential_unit="trial",
            designation=APPROVED_DESIGNATIONS[0],
            limitations=(),
        )
    with pytest.raises(ValueError, match="video role"):
        service.build_specification(
            figure_id="trial_angle_rmse",
            result=result,
            capstone=None,
            video_role="Verified clinical accuracy",
            evidence_class=APPROVED_EVIDENCE_CLASSES[0],
            independence=APPROVED_INDEPENDENCE_DECLARATIONS[0],
            inferential_unit="trial",
            designation=APPROVED_DESIGNATIONS[0],
            limitations=("Monocular",),
        )


def test_retired_campaign_figures_and_clean_export_are_unavailable(tmp_path):
    service = ScientificFigureService()
    assert service.catalogue()
    assert all(item.required_source == "run_result" for item in service.catalogue())
    with pytest.raises(ValueError, match="unknown scientific figure"):
        service.definition("k8_evidence_matrix")
    result = _demo_result()
    specification = _specification(service, result)
    with pytest.raises(PermissionError, match="diagnostic export only"):
        service.export_figure_bundle(result, specification, tmp_path, mode=PublicationExportMode.CLEAN)
    with pytest.raises(ValueError, match="campaign evidence"):
        _specification(service, result, capstone=object())
