from __future__ import annotations

import importlib.util
import json
import statistics
import sys
from pathlib import Path

import pytest

APP_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = APP_ROOT.parent
MANIFEST_PATH = APP_ROOT / "config" / "trials.json"
SCHEMA_PATH = APP_ROOT / "config" / "trials.schema.json"
TOOL_PATH = APP_ROOT / "tools" / "video_manifest.py"


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_manifest_tool():
    spec = importlib.util.spec_from_file_location("corpus_video_manifest", TOOL_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def manifest() -> dict:
    return _load_json(MANIFEST_PATH)


@pytest.fixture(scope="module")
def observed_corpus() -> dict:
    tool = _load_manifest_tool()
    return tool.inventory(
        REPOSITORY_ROOT / "measurments", include_hashes=True, use_video_probe=False
    )


def test_manifest_and_schema_are_parseable(manifest: dict) -> None:
    schema = _load_json(SCHEMA_PATH)
    assert manifest["schema_version"] == "1.0.0"
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert schema["properties"]["trials"]["minItems"] == 22
    assert schema["properties"]["trials"]["maxItems"] == 22


def test_optional_json_schema_validation(manifest: dict) -> None:
    jsonschema = pytest.importorskip("jsonschema")
    validator = jsonschema.Draft202012Validator(_load_json(SCHEMA_PATH))
    errors = sorted(validator.iter_errors(manifest), key=lambda error: list(error.path))
    assert not errors, "\n".join(
        f"{list(error.path)}: {error.message}" for error in errors
    )


def test_manifest_matches_all_retained_file_identities(
    manifest: dict, observed_corpus: dict
) -> None:
    tool = _load_manifest_tool()
    errors = tool.validate_manifest(manifest, observed_corpus, REPOSITORY_ROOT)
    assert not errors, "\n".join(errors)


def test_all_22_csvs_have_the_expected_eight_node_contract(observed_corpus: dict) -> None:
    csv_items = observed_corpus["csv"]
    assert len(csv_items) == 22
    assert [Path(item["path"]).name for item in csv_items] == [
        *(f"E1_{index}.csv" for index in range(1, 8)),
        *(f"E2_{index}.csv" for index in range(1, 8)),
        *(f"E3_{index}.csv" for index in range(1, 9)),
    ]
    for item in csv_items:
        assert item["sensor_labels"] == [f"S{index}" for index in range(1, 9)]
        assert item["inertial_channel_count"] == 48
        assert item["emg_channel_count"] == 8
        assert item["inertial_sampling_hz"] == pytest.approx(148.1481)
        assert item["start_trigger_method"] == "None"
        assert item["stop_trigger_method"] == "None"
        assert item["padding"]["leading_zero_padding_present"] is True
        assert item["padding"]["complete_node_zero_samples_inside_common_interval"] == 0
    assert sum(item["padding"]["trailing_zero_padding_present"] for item in csv_items) == 21
    durations = [item["common_live_interval"]["duration_s"] for item in csv_items]
    assert statistics.median(durations) == pytest.approx(8.56575)
    assert min(durations) == pytest.approx(5.08275)
    assert max(durations) == pytest.approx(10.96875)


def test_series_counts_directions_and_visible_event_order_are_explicit(manifest: dict) -> None:
    trials = manifest["trials"]
    assert len(trials) == 22
    assert sum(trial["series_id"] == "E1" for trial in trials) == 7
    assert sum(trial["series_id"] == "E2" for trial in trials) == 7
    assert sum(trial["series_id"] == "E3" for trial in trials) == 8
    directions = [trial["movement"]["direction_label"] for trial in trials]
    assert directions.count("extension_to_flexion") == 13
    assert directions.count("flexion_to_extension") == 9

    by_id = {trial["trial_id"]: trial for trial in trials}
    assert [
        by_id[f"E3_{index}"]["video_association"]["visible_event_order"]
        for index in range(1, 9)
    ] == [1, 2, 3, 4, 5, 7, 8, 9]


def test_e3_unmatched_transition_cannot_be_silently_reassigned(manifest: dict) -> None:
    assert len(manifest["unmatched_video_events"]) == 1
    event = manifest["unmatched_video_events"][0]
    assert event["video_id"] == "E3"
    assert event["visible_event_order"] == 6
    assert event["direction_label"] == "flexion_to_extension"
    assert event["csv_partner"] is None
    assert event["disposition"] == "excluded_from_trial_mapping"
    window = event["candidate_active_transition_pts_s"]
    assert window["start_s"] == pytest.approx(85.09)
    assert window["end_s"] == pytest.approx(87.37)
    assert window["boundary_uncertainty_s"] is None


def test_raw_video_names_and_legacy_pose_aliases_remain_distinct(manifest: dict) -> None:
    expected = {"E1": "V1", "E2": "V2", "E3": "V3"}
    assert {video["video_id"]: video["legacy_audit_alias"] for video in manifest["videos"]} == expected
    for video in manifest["videos"]:
        video_id = video["video_id"]
        legacy = video["legacy_audit_alias"]
        assert video["raw_filename"] == f"{video_id}.MOV"
        assert video["source"]["path"] == f"measurments/video/Public/{video_id}.MOV"
        assert video["observed_video"]["video_codec"] == "hevc"
        assert video["observed_video"]["pixel_format"] == "yuv420p10le"
        assert video["observed_video"]["bit_depth"] == 10
        assert video["pose_landmarks"]["path"].endswith(f"/{legacy}_pose_landmarks.csv")
        assert video["pose_landmarks"]["mapped_raw_video_id"] == video_id
        assert video["pose_landmarks"]["optional"] is True


def test_every_video_window_is_only_an_approximate_seek_candidate(manifest: dict) -> None:
    durations = {
        video["video_id"]: video["observed_video"]["duration_s"]
        for video in manifest["videos"]
    }
    for trial in manifest["trials"]:
        association = trial["video_association"]
        window = association["candidate_active_transition_pts_s"]
        assert 0 <= window["start_s"] < window["end_s"] <= durations[association["video_id"]]
        assert window["status"] == "approximate_not_synchronized"
        assert window["boundary_uncertainty_s"] is None
        assert association["association_confidence"]["level"] == "moderate"
        assert association["timing_confidence"]["level"] == "low"
        assert association["manually_verified_sync_offset_s"] is None
        assert association["manually_verified_clock_drift_ppm"] is None
