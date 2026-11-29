"""Independent adversarial review of immutable Methods evidence boundaries.

All artifacts are synthetic. These checks neither read corpus inputs nor run an
estimator, calibration search, application instance or retained session.
"""

import json
from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest

from cervical_imu_lab.estimation import corpus_comparison
from cervical_imu_lab.estimation.comparison_runner import ComparisonMissingData
from cervical_imu_lab.estimation.comparison_specs import (
    AnalysisScope,
    ComparisonFamily,
    EvidenceDigest,
    EvidenceSnapshot,
    ScopeKind,
    StaticCalibrationSource,
    StaticCalibrationSpec,
)
from cervical_imu_lab.estimation.corpus_comparison import (
    EVIDENCE_SCHEMA,
    ComparisonEvidenceResolver,
    CorpusComparisonExecutionAdapter,
    ReviewedStaticInterval,
    SharedFunctionalAxes,
)
from cervical_imu_lab.services.calibration_review import CalibrationReview, CalibrationScope
from cervical_imu_lab.services.methods_evidence import (
    MethodsCalibrationReceipt,
    MethodsCalibrationSnapshot,
    axes_from_snapshot,
    build_axis_selection,
)
from cervical_imu_lab.services.methods_study import StudyDraft, StudyEvidence, build_effective_study


def _receipt():
    return MethodsCalibrationReceipt(
        review=CalibrationReview(
            CalibrationScope("critical-fixture", "trial-a", "a" * 64),
            window_s=(0.1, 0.7),
            request="reviewed_window",
            time_basis="trial_relative",
            config_sha256="c" * 64,
            native_time_origin_s=12.5,
        ),
        native_bounds_s=(12.5, 14.5),
        native_window_s=(12.6, 13.2),
        sensor_ids=("S1", "S2"),
        source_path="synthetic/trial-a.csv",
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("native_time_origin_s", 0.0),
        ("review_request_sha256", "f" * 64),
        ("methods_calibration_acceptance", "accepted"),
        ("acceptance_reference_status", "verified_reference"),
    ],
)
def test_receipt_derived_identity_or_acceptance_tampering_is_rejected(field, value):
    payload = _receipt().to_dict()
    payload[field] = value
    with pytest.raises(ValueError):
        MethodsCalibrationReceipt.from_dict(payload)


def test_receipt_snapshot_is_not_relabelled_as_another_session():
    receipt = _receipt()
    with pytest.raises(ValueError, match="another session"):
        MethodsCalibrationSnapshot("different-session", (receipt,))


def test_snapshot_source_identity_is_immutable_and_affects_aggregate():
    receipt = _receipt()
    before = MethodsCalibrationSnapshot("critical-fixture", (receipt,))
    before_json = before.to_dict()
    changed_review = replace(receipt.review, scope=replace(receipt.review.scope, source_sha256="b" * 64))
    after = MethodsCalibrationSnapshot("critical-fixture", (replace(receipt, review=changed_review),))
    assert after.snapshot_sha256 != before.snapshot_sha256
    assert before.to_dict() == before_json
    assert "acceptance" in before.to_dict()["receipts"][0]["review"]
    assert before.to_dict()["receipts"][0]["review"]["acceptance"] is None


def test_named_typed_calibration_source_cannot_omit_its_snapshot():
    snapshot = MethodsCalibrationSnapshot("critical-fixture", (_receipt(),))
    study = build_effective_study(
        StudyDraft(
            ComparisonFamily.MATCHED_ORIENTATION, static_source=StaticCalibrationSource.INVESTIGATOR_REVIEWED
        ),
        StudyEvidence(reviewed_static=snapshot.static_spec),
    )
    manifest = study.build_manifest(
        AnalysisScope(ScopeKind.EXPLICIT_TRIALS, ("trial-a",)),
        sources=(EvidenceDigest("trial:trial-a", "a" * 64), *snapshot.source_digests()),
        code_identity=EvidenceDigest("code", "c" * 64),
        evidence_snapshots=(snapshot.manifest_snapshot,),
    )
    executor = SimpleNamespace(
        evidence=snapshot.to_resolver(),
        entries={"trial-a": {"source_csv": {"sha256": "a" * 64}}},
    )
    CorpusComparisonExecutionAdapter._validate_methods_evidence(executor, manifest)
    with pytest.raises(ValueError):
        CorpusComparisonExecutionAdapter._validate_methods_evidence(
            executor, replace(manifest, evidence_snapshots=())
        )


@pytest.mark.parametrize("change", ["origin", "end", "sensors", "source"])
def test_calibration_rechecks_receipt_against_actual_prepared_identity(change, monkeypatch, tmp_path):
    snapshot = MethodsCalibrationSnapshot("critical-fixture", (_receipt(),))
    study = build_effective_study(
        StudyDraft(
            ComparisonFamily.MATCHED_ORIENTATION, static_source=StaticCalibrationSource.INVESTIGATOR_REVIEWED
        ),
        StudyEvidence(reviewed_static=snapshot.static_spec),
    )
    aligned = SimpleNamespace(time_s=np.linspace(12.5, 14.5, 201), sensor_ids=("S1", "S2"))
    prepared = SimpleNamespace(aligned=aligned, source_sha256="a" * 64)
    executor = CorpusComparisonExecutionAdapter(
        repo_root=tmp_path, entries={}, geometry_provider=object(), evidence=snapshot.to_resolver(),
    )
    attempt = SimpleNamespace(trial_id="trial-a", configuration=study.baseline.configuration)
    calibration_calls = []
    monkeypatch.setattr(
        corpus_comparison, "calibrate_static_window", lambda *args: calibration_calls.append(args)
    )
    if change == "origin":
        aligned.time_s = np.linspace(0.0, 2.0, 201)
    elif change == "end":
        aligned.time_s = np.linspace(12.5, 15.5, 301)
    elif change == "sensors":
        aligned.sensor_ids = ("S2", "S1")
    else:
        prepared.source_sha256 = "d" * 64
    with pytest.raises((ValueError, ComparisonMissingData)):
        CorpusComparisonExecutionAdapter._calibration(executor, attempt, prepared)
    assert not calibration_calls


def test_matching_receipt_still_runs_numerical_acceptance(monkeypatch, tmp_path):
    snapshot = MethodsCalibrationSnapshot("critical-fixture", (_receipt(),))
    study = build_effective_study(
        StudyDraft(
            ComparisonFamily.MATCHED_ORIENTATION, static_source=StaticCalibrationSource.INVESTIGATOR_REVIEWED
        ),
        StudyEvidence(reviewed_static=snapshot.static_spec),
    )
    aligned = SimpleNamespace(time_s=np.linspace(12.5, 14.5, 201), sensor_ids=("S1", "S2"))
    prepared = SimpleNamespace(aligned=aligned, source_sha256="a" * 64)
    executor = CorpusComparisonExecutionAdapter(
        repo_root=tmp_path, entries={}, geometry_provider=object(), evidence=snapshot.to_resolver(),
    )
    attempt = SimpleNamespace(trial_id="trial-a", configuration=study.baseline.configuration)
    calibration_calls = []
    monkeypatch.setattr(
        corpus_comparison, "calibrate_static_window", lambda *args: calibration_calls.append(args)
    )
    CorpusComparisonExecutionAdapter._calibration(executor, attempt, prepared)
    assert len(calibration_calls) == 1
    _, configuration = calibration_calls[0]
    assert (configuration.start_s, configuration.end_s) == pytest.approx((12.6, 13.2))


@pytest.mark.parametrize("change", ["changed", "missing"])
def test_start_validation_reads_actual_source_before_cache_reuse(tmp_path, change, monkeypatch):
    source = tmp_path / "synthetic-source.csv"
    source.write_bytes(b"synthetic raw source identity, not a real recording")
    digest = sha256(source.read_bytes()).hexdigest()
    study = build_effective_study(StudyDraft(ComparisonFamily.MATCHED_ORIENTATION))
    manifest = study.build_manifest(
        AnalysisScope(ScopeKind.EXPLICIT_TRIALS, ("trial-a",)),
        sources=(
            EvidenceDigest("trial:trial-a", digest),
            EvidenceDigest("common_pipeline", study.common_pipeline.common_pipeline_sha256),
        ),
        code_identity=EvidenceDigest("code", "c" * 64),
    )
    executor = CorpusComparisonExecutionAdapter(
        repo_root=tmp_path,
        entries={"trial-a": {"source_csv": {"sha256": digest, "path": source.name}}},
        geometry_provider=SimpleNamespace(source_hashes=lambda: {}),
    )
    monkeypatch.setattr(
        corpus_comparison,
        "load_delsys_csv",
        lambda *_args: pytest.fail("Validation must not decode/run real trial pipeline"),
    )
    executor.validate_manifest(manifest)
    if change == "changed":
        source.write_bytes(b"changed source, catalogue unchanged")
    else:
        source.unlink()
    with pytest.raises((ValueError, OSError)):
        executor.validate_manifest(manifest)


def _external_static_fixture(tmp_path):
    payload = {
        "schema": EVIDENCE_SCHEMA,
        "kind": "reviewed_static",
        "trials": {"trial-a": {"start_s": 12.6, "end_s": 13.2}},
    }
    path = tmp_path / "external_static.json"
    path.write_bytes(json.dumps(payload, indent=3).encode("utf-8"))
    original = path.read_bytes()
    digest = sha256(original).hexdigest()
    resolver = ComparisonEvidenceResolver.from_json_files(reviewed_static_path=path)
    (snapshot,) = resolver.evidence_snapshots
    study = build_effective_study(
        StudyDraft(
            ComparisonFamily.MATCHED_ORIENTATION, static_source=StaticCalibrationSource.INVESTIGATOR_REVIEWED
        ),
        StudyEvidence(
            reviewed_static=StaticCalibrationSpec(StaticCalibrationSource.INVESTIGATOR_REVIEWED, digest)
        ),
    )
    manifest = study.build_manifest(
        AnalysisScope(ScopeKind.EXPLICIT_TRIALS, ("trial-a",)),
        sources=(
            EvidenceDigest("trial:trial-a", "a" * 64),
            EvidenceDigest("reviewed_static", digest),
            EvidenceDigest(snapshot.name, snapshot.sha256),
        ),
        code_identity=EvidenceDigest("code", "c" * 64),
        evidence_snapshots=(snapshot,),
    )
    return original, resolver, snapshot, manifest


def test_external_static_retains_exact_import_without_new_session_acceptance(tmp_path):
    original, resolver, snapshot, manifest = _external_static_fixture(tmp_path)
    payload = json.loads(snapshot.canonical_json)
    assert bytes.fromhex(payload["original_bytes_hex"]) == original
    assert payload["evidence_sha256"] == sha256(original).hexdigest()
    assert payload["source_review_acceptance"] == "legacy_schema_no_session_acceptance_claim"
    CorpusComparisonExecutionAdapter._validate_methods_evidence(SimpleNamespace(evidence=resolver), manifest)


@pytest.mark.parametrize("change", ["interval", "original_bytes", "omitted_snapshot"])
def test_external_static_provenance_cannot_diverge_at_execution(tmp_path, change):
    _, resolver, snapshot, manifest = _external_static_fixture(tmp_path)
    if change == "interval":
        resolver = ComparisonEvidenceResolver(
            reviewed_static={"trial-a": replace(resolver.reviewed_static["trial-a"], start_s=12.7)},
            evidence_snapshots=resolver.evidence_snapshots,
        )
    elif change == "original_bytes":
        payload = json.loads(snapshot.canonical_json)
        payload["original_bytes_hex"] = b"not the original imported file".hex()
        rewritten = EvidenceSnapshot(snapshot.name, json.dumps(payload))
        manifest = replace(
            manifest,
            sources=tuple(
                EvidenceDigest(item.name, rewritten.sha256) if item.name == snapshot.name else item
                for item in manifest.sources
            ),
            evidence_snapshots=(rewritten,),
        )
        resolver = ComparisonEvidenceResolver(
            reviewed_static=resolver.reviewed_static, evidence_snapshots=(rewritten,)
        )
    else:
        manifest = replace(manifest, evidence_snapshots=())
    with pytest.raises((ValueError, ComparisonMissingData)):
        CorpusComparisonExecutionAdapter._validate_methods_evidence(
            SimpleNamespace(evidence=resolver), manifest
        )


@pytest.mark.parametrize(
    "start,stop", [(float("nan"), 1.0), (0.0, float("nan")), (0.0, float("inf")), (float("-inf"), 1.0)]
)
def test_external_static_interval_rejects_nonfinite_time(start, stop):
    with pytest.raises(ValueError):
        ReviewedStaticInterval("trial-a", start, stop, "a" * 64)


def _axis_file(tmp_path, contributor, *, sensors=("S1", "S2"), frame="sensor_local_xyz"):
    payload = {
        "schema": EVIDENCE_SCHEMA,
        "kind": "shared_axes",
        "sensor_ids": list(sensors),
        "axes_sensor_frame": [[0.0, 1.0, 0.0]] * len(sensors),
        "contributing_trial_ids": [contributor],
        "coordinate_frame": frame,
    }
    path = tmp_path / (contributor + ".json")
    path.write_bytes(json.dumps(payload, indent=2).encode("utf-8"))
    return path


def test_mapping_is_per_target_not_union_leakage_and_retains_original_bytes(tmp_path):
    first = _axis_file(tmp_path, "trial-b")
    second = _axis_file(tmp_path, "trial-a")
    resolver = ComparisonEvidenceResolver.from_json_files(shared_axes_paths=(first, second))
    hash_a, hash_b = sha256(first.read_bytes()).hexdigest(), sha256(second.read_bytes()).hexdigest()
    spec, sources, snapshot = build_axis_selection(
        {"trial-a": hash_a, "trial-b": hash_b}, resolver.shared_axes
    )
    assert {row.trial_id: row.evidence_sha256 for row in spec.trial_evidence} == {
        "trial-a": hash_a,
        "trial-b": hash_b,
    }
    assert spec.contributing_trial_ids == ("trial-a", "trial-b")
    assert snapshot.sha256 in {source.sha256 for source in sources}
    restored = axes_from_snapshot(snapshot)
    assert restored[hash_a].source_bytes == first.read_bytes()
    assert restored[hash_b].source_bytes == second.read_bytes()
    for trial, digest in (("trial-a", hash_b), ("trial-b", hash_a)):
        with pytest.raises(ValueError, match="contributed"):
            build_axis_selection({trial: digest}, resolver.shared_axes)


def test_rehashed_snapshot_cannot_change_axis_under_original_artifact_identity(tmp_path):
    path = _axis_file(tmp_path, "training")
    resolver = ComparisonEvidenceResolver.from_json_files(shared_axes_paths=(path,))
    digest = sha256(path.read_bytes()).hexdigest()
    _, _, snapshot = build_axis_selection({"trial-a": digest}, resolver.shared_axes)
    payload = json.loads(snapshot.canonical_json)
    payload["artifacts"][digest]["axes_sensor_frame"][0] = [1.0, 0.0, 0.0]
    rewritten = EvidenceSnapshot(snapshot.name, json.dumps(payload))
    with pytest.raises(ValueError):
        axes_from_snapshot(rewritten)


@pytest.mark.parametrize("sensor_ids", [(), ("S1", "S1"), ("", "S2")])
def test_axis_sensor_identity_is_explicit_and_unique(sensor_ids):
    with pytest.raises(ValueError):
        SharedFunctionalAxes(
            sensor_ids,
            np.asarray([[0.0, 1.0, 0.0]] * len(sensor_ids)).reshape(-1, 3),
            ("training",),
            "a" * 64,
        )


def test_imported_wrong_coordinate_frame_is_not_promoted_to_sensor_frame(tmp_path):
    path = _axis_file(tmp_path, "training", frame="world_xyz")
    with pytest.raises(ValueError):
        ComparisonEvidenceResolver.from_json_files(shared_axes_paths=(path,))
