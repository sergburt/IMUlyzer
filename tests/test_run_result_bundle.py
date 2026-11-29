from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pytest

from cervical_imu_lab.services.models import EvidenceTier, RunMode, RunResult
from cervical_imu_lab.services.run_result_bundle import (
    export_run_result_bundle,
    inspect_run_result_bundle,
    load_run_result_bundle,
    run_result_semantic_sha256,
)


def _result(*, mode: RunMode = RunMode.COMMITTED) -> RunResult:
    time_s = np.linspace(0.0, 1.0, 5)
    positions = np.zeros((5, 2, 3), dtype=np.float64)
    positions[:, 1, 0] = np.linspace(0.0, 12.0, 5)
    orientations = np.column_stack((np.zeros(5), np.linspace(0.0, 18.0, 5)))
    return RunResult(
        generation_id=9,
        run_id="RUN-BUNDLE-001",
        mode=mode,
        evidence_tier=EvidenceTier.CORPUS_REGRESSION_VERIFIED,
        algorithm_name="test algorithm",
        algorithm_version="1.2.3",
        frame="S8-relative physiological",
        position_unit="mm",
        angle_unit="deg",
        time_s=time_s,
        positions=positions,
        orientations_deg=orientations,
        signal_series={"signal": np.arange(5, dtype=np.float32)},
        trial_series={"E1_1": np.linspace(0.0, 4.0, 5), "E2_1": np.linspace(0.0, 8.0, 5)},
        metrics={"rmse": 1.25, "missing": 0},
        diagnostics={"model_source": "workbook", "optional": float("nan")},
        parameters={"smooth": 0.2, "enabled": True},
        context={"review": {"status": "locked"}},
        warnings=("research-only",),
        arrays={
            "phase_fraction": np.linspace(0.0, 1.0, 5),
            "valid": np.asarray([[True, True], [True, False], [True, True], [True, True], [True, True]]),
            "labels": np.asarray(["a", "b", "c", "d", "e"]),
        },
        source_hashes={"source": "a" * 64},
        completed_at=datetime(2026, 8, 28, 8, 0, tzinfo=UTC),
    )


def test_run_result_bundle_round_trips_losslessly_and_deterministically(tmp_path: Path) -> None:
    result = _result()
    first = export_run_result_bundle(result, tmp_path / "first.zip")
    second = export_run_result_bundle(result, tmp_path / "second.zip")

    assert first.read_bytes() == second.read_bytes()
    restored = load_run_result_bundle(first)
    assert restored.run_id == result.run_id
    assert restored.mode is RunMode.COMMITTED
    assert tuple(restored.trial_series) == tuple(sorted(result.trial_series))
    assert np.array_equal(restored.positions, result.positions)
    assert np.array_equal(restored.arrays["valid"], result.arrays["valid"])
    assert np.array_equal(restored.arrays["labels"], result.arrays["labels"])
    assert np.isnan(restored.diagnostics["optional"])
    assert run_result_semantic_sha256(restored) == run_result_semantic_sha256(result)

    inspection = inspect_run_result_bundle(first)
    assert inspection.valid
    assert inspection.run_result_sha256 == run_result_semantic_sha256(result)
    assert inspection.trial_ids == ("E1_1", "E2_1")


def test_run_result_bundle_derives_campaign_identity_from_result_provenance(
    tmp_path: Path,
) -> None:
    result = _result()
    geometry_sha = "c" * 64
    corpus_sha = "d" * 64
    bound = replace(
        result,
        diagnostics={
            **result.diagnostics,
            "initial_geometry": {
                "source_kind": "workbook",
                "source_sha256": geometry_sha,
                "video_role": "none",
            },
            "per_trial_summary": {
                "E1_1": {"series": "E1"},
                "E2_1": {"series": "E2"},
            },
        },
        source_hashes={
            "E1_1": "a" * 64,
            "E2_1": "b" * 64,
            "initial_coordinates.xlsx": geometry_sha,
            "trials.json": corpus_sha,
        },
    )

    inspection = inspect_run_result_bundle(
        export_run_result_bundle(bound, tmp_path / "bound.zip")
    )

    assert inspection.valid
    identity = dict(inspection.publication_identity or {})
    assert identity["trial_keys"] == ["E1:E1_1", "E2:E2_1"]
    assert identity["trial_imu_source_identity_by_key"]["E1:E1_1"][
        "source_csv_sha256"
    ] == "a" * 64
    assert identity["corpus_manifest_sha256"] == corpus_sha
    assert identity["initial_geometry_source_sha256"] == geometry_sha
    assert len(identity["numerical_configuration_sha256"]) == 64


def test_run_result_bundle_rejects_changed_array_bytes(tmp_path: Path) -> None:
    original = export_run_result_bundle(_result(), tmp_path / "result.zip")
    changed = tmp_path / "changed.zip"
    with ZipFile(original, "r") as source, ZipFile(changed, "w", compression=ZIP_DEFLATED) as target:
        for info in source.infolist():
            payload = source.read(info.filename)
            if info.filename == "arrays/0000.npy":
                payload = payload[:-1] + bytes([payload[-1] ^ 0x01])
            target.writestr(info.filename, payload)

    with pytest.raises(ValueError, match="array bytes"):
        load_run_result_bundle(changed)
    assert not inspect_run_result_bundle(changed).valid


def test_run_result_bundle_rejects_unregistered_members_and_preview_results(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="committed"):
        export_run_result_bundle(_result(mode=RunMode.PREVIEW), tmp_path / "preview.zip")

    original = export_run_result_bundle(_result(), tmp_path / "result.zip")
    changed = tmp_path / "extra.zip"
    with ZipFile(original, "r") as source, ZipFile(changed, "w", compression=ZIP_DEFLATED) as target:
        for info in source.infolist():
            target.writestr(info.filename, source.read(info.filename))
        target.writestr("extra.txt", b"not declared")
    with pytest.raises(ValueError, match="unregistered members"):
        load_run_result_bundle(changed)
