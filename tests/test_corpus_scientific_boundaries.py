from __future__ import annotations

import json
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = APP_ROOT / "config" / "trials.json"
DOCUMENT_PATH = APP_ROOT / "docs" / "corpus_evidence.md"


def _manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def _all_text(value: object) -> str:
    return json.dumps(value, ensure_ascii=False).lower()


def test_only_dataset_scope_cannot_masquerade_as_population_replication() -> None:
    manifest = _manifest()
    policy = manifest["evidence_policy"]
    assert policy["participant_count"] == 1
    assert policy["session_count"] == 1
    assert policy["attachment_configuration_count"] == 1
    assert policy["independent_remount_count"] == 0
    assert policy["technical_trial_count"] == 22
    assert policy["biological_replicate_count"] == 1
    assert all(trial["analytical_unit"] == "technical_movement_recording" for trial in manifest["trials"])
    limitation_ids = {item["id"] for item in manifest["corpus_limitations"]}
    assert {"single_participant", "single_session", "single_attachment"} <= limitation_ids


def test_video_and_pose_artifacts_are_never_ground_truth() -> None:
    manifest = _manifest()
    policy = manifest["evidence_policy"]
    assert policy["video_is_ground_truth"] is False
    assert policy["hardware_synchronization_present"] is False
    assert policy["anatomical_ground_truth_present"] is False
    for video in manifest["videos"]:
        assert video["ground_truth"] is False
        assert video["hardware_synchronized"] is False
        assert video["evidence_role"] == "observational_context_and_candidate_phase_reference"
        assert video["pose_landmarks"]["calibration_status"] == "uncalibrated_not_ground_truth"
        assert video["observed_video"]["presentation_timestamps_variable"] is True
        assert video["observed_video"]["wall_clock_or_local_recording_time_present"] is False


def test_c0_to_c7_is_intended_placement_not_validated_bone_correspondence() -> None:
    identity = _manifest()["acquisition_model"]["sensor_identity"]
    mapping = identity["intended_level_mapping"]
    assert [item["node_id"] for item in mapping] == [f"S{index}" for index in range(1, 9)]
    assert [item["investigator_label"] for item in mapping] == [f"C{index}" for index in range(8)]
    assert [item["y_mm"] for item in mapping] == [1, 24, 48, 72, 96, 120, 144, 168]
    assert identity["intended_surface_order"] == "cranial_to_caudal"
    assert identity["mapping_status"] == (
        "investigator_confirmed_intended_placement_not_imaging_verified"
    )
    assert identity["anatomical_correspondence_validated"] is False
    assert "stale" in identity["stale_conflict_note"].lower()


def test_attachment_and_soft_tissue_unknowns_are_explicit() -> None:
    manifest = _manifest()
    limitations = {item["id"]: item["statement"] for item in manifest["corpus_limitations"]}
    required_ids = {
        "single_attachment",
        "attachment_and_sensor_confounding",
        "soft_tissue_artefact_unmeasured",
        "holder_and_adhesive_mechanics_unmeasured",
        "thorax_reference_absent",
    }
    assert required_ids <= set(limitations)
    attachment_text = _all_text(manifest["validation_requirements"]["attachment_and_soft_tissue"])
    for term in ("remount", "adhesive", "slip", "lift-off", "skin motion", "bone-referenced"):
        assert term in attachment_text
    serialized = _all_text(manifest)
    assert "the common carrier" not in serialized
    assert "mechanically continuous carrier" in serialized


def test_biomechanics_claims_are_gated_by_independent_reference_validation() -> None:
    requirements = _manifest()["validation_requirements"]
    assert requirements["timing"]["status"] == "not_met"
    assert requirements["sensor_and_segment_calibration"]["status"] == "not_met"
    assert requirements["biomechanics_reference"]["status"] == "not_met"
    assert requirements["dataset_generalization"]["status"] == "not_met"

    timing = _all_text(requirements["timing"])
    sensor = _all_text(requirements["sensor_and_segment_calibration"])
    biomechanics = _all_text(requirements["biomechanics_reference"])
    generalization = _all_text(requirements["dataset_generalization"])
    assert all(term in timing for term in ("hardware event", "offset", "jitter", "clock drift"))
    assert all(term in sensor for term in ("bias/scale", "sensor-to-holder", "sensor swaps"))
    assert all(term in biomechanics for term in ("hardware-synchronized", "3d reference", "bone-referenced"))
    assert all(term in generalization for term in ("multi-participant", "hold out participants", "failures"))
    assert "pre-specified" in requirements["acceptance_threshold_policy"]
    assert "none" in requirements["acceptance_threshold_policy"]


def test_document_preserves_double_integration_and_observability_limits() -> None:
    text = " ".join(DOCUMENT_PATH.read_text(encoding="utf-8").lower().split())
    for phrase in (
        "not calibrated ground truth",
        "candidate phase references",
        "double integration",
        "gravity leakage",
        "soft-tissue artefact",
        "optical skin markers alone",
        "one participant",
        "one unchanged holder/adhesive attachment configuration",
    ):
        assert phrase in text
