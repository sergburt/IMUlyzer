"""Portable Processing drafts, without RUNs, tracking arrays or Data review evidence."""

import json
import math
from copy import deepcopy
from pathlib import Path

from cervical_imu_lab.persistence.hashing import hash_object
from cervical_imu_lab.persistence.session_store import _atomic_json
from cervical_imu_lab.services.models import canonical_parameter_values
from cervical_imu_lab.services.processing_geometry import restore_geometry, validate_video_mapping
from cervical_imu_lab.video.trial_alignment import capture_alignment, inspect_video, validate_alignment

SCHEMA = "cervical_imu_lab.processing_setup.v2"
LEGACY_SCHEMA = "cervical_imu_lab.processing_setup.v1"
MAX_BYTES = 8 * 1024 * 1024


def setup_path(path):
    path = Path(path).expanduser()
    name = path.name
    if name.lower().endswith(".processingsetup.json"):
        return path
    if name.lower().endswith(".processingsetup"):
        return path.with_name(name + ".json")
    return path.with_name((name[:-5] if name.lower().endswith(".json") else name) + ".processingsetup.json")


def path_key(path):
    return str(Path(path).resolve()).casefold()


def save_setup(state, path, timing_provider):
    """Read source evidence off the GUI thread, then write one atomic JSON copy."""
    state = deepcopy(state)
    from cervical_imu_lab.services.data_setup import validate_data_setup

    validate_data_setup(state.get("data_setup"), state.get("data_setup"))
    selected = state["estimators"]["selected"]
    if not selected or state["estimators"]["primary"] not in selected:
        raise ValueError("Select at least one estimator and include the primary estimator before saving")
    draft = state["video_segments"]
    paths = {path_key(p): p for p in draft["sources"].values() if p}
    for videos in draft["segments"].values():
        paths.update({path_key(p): p for p in videos if p})
    videos = {}
    for key, source in paths.items():
        video = inspect_video(source)
        if not video.get("sha256") or not video.get("timeline"):
            raise ValueError(f"Cannot verify linked video {source}: {video.get('error', 'missing identity')}")
        videos[key] = video
    alignments = {}
    for trial, entries in draft["segments"].items():
        mapped = {path: row for path, row in entries.items() if path}
        if not mapped:
            continue
        if timing_provider is None:
            raise ValueError("Aligned IMU timing is unavailable; load Data before saving segment mappings")
        raw = timing_provider(trial)
        alignments[trial] = {
            path_key(source): capture_alignment(trial, raw["native_time_s"], raw["source_sha256"],
                                                row["start_s"], videos[path_key(source)],
                                                legacy=row.get("legacy_segment"))
            for source, row in mapped.items()}
    payload = {
        "schema": SCHEMA, "file_kind": "Processing setup; not a full experiment session",
        "state": state, "video_identities": videos, "alignments": alignments,
        "scope": "All-series Data and Processing setup; no RUNs, tracks or calibration acceptance evidence",
    }
    payload["setup_sha256"] = hash_object(payload)
    if len(json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8")) > MAX_BYTES:
        raise ValueError("Processing setup exceeds the supported size")
    destination = setup_path(path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    _atomic_json(destination, payload)
    return destination


def read_setup(path, current, specs, timing_provider):
    """Validate the whole import before any live controls or source links change."""
    path = Path(path)
    if path.stat().st_size > MAX_BYTES:
        raise ValueError("Processing setup exceeds the supported size")
    payload = json.loads(path.read_text(encoding="utf-8"),
                         parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"Invalid {value}")))
    if not isinstance(payload, dict) or payload.get("schema") not in (SCHEMA, LEGACY_SCHEMA):
        raise ValueError("Choose a .processingsetup.json file, not a Video setup or full experiment session")
    if payload.get("setup_sha256") != hash_object({k: v for k, v in payload.items() if k != "setup_sha256"}):
        raise ValueError("Processing setup identity mismatch")
    state = deepcopy(payload["state"])
    from cervical_imu_lab.services.data_setup import validate_data_setup

    if payload["schema"] == SCHEMA or "data_setup" in state:
        validate_data_setup(state.get("data_setup"), current.get("data_setup"))
        if set(state["data_setup"]["trials"]) != set(state["trial_ids"]):
            raise ValueError("Data setup must include every saved trial")
    from cervical_imu_lab.services.tracking_library import validate_selections

    validate_selections(state.get("tracking_selections", {}))
    if type(state.get("allow_workbook_fallback", False)) is not bool:
        raise ValueError("Invalid workbook fallback choice in Processing setup")
    if set(state["parameters"]) != {spec.key for spec in specs}:
        raise ValueError("Processing setup parameters do not match this application/adapter")
    for spec in specs:
        value = state["parameters"][spec.key]
        if (spec.kind == "bool" and type(value) is not bool
                or spec.kind == "int" and type(value) is not int
                or spec.kind == "float" and type(value) not in (int, float)
                or type(value) in (int, float) and not math.isfinite(value)):
            raise ValueError(f"Invalid Processing parameter {spec.key}")
    state["parameters"] = canonical_parameter_values(specs, state["parameters"])
    branches = state["estimators"]
    if (not branches["selected"] or len(set(branches["selected"])) != len(branches["selected"])
            or not set(branches["selected"]) <= set(current["estimator_ids"])
            or branches["primary"] not in branches["selected"]):
        raise ValueError("Processing setup has incompatible estimator choices")
    if state["active_trial"] not in current["trial_ids"]:
        raise ValueError("Processing setup active trial is absent from this session; load matching Data")
    views = state["views"]
    if (any(type(views[key]) is not bool for key in ("sensor_names", "live_preview", "advanced"))
            or not set(views["trajectories"]) <= set(current["trajectory_ids"])):
        raise ValueError("Processing setup has unsupported view settings")
    geometry = state.get("geometry")
    if geometry is not None:
        if current.get("geometry") is None:
            raise ValueError("This adapter cannot restore a Processing geometry source")
        provider = restore_geometry(geometry)
        if provider.source_kind == "video_holder_geometry":
            validate_video_mapping(provider)
        elif provider.source_kind != "workbook":
            raise ValueError("Unsupported Processing geometry source")

    draft = state["video_segments"]
    if draft.get("schema") != 2:
        raise ValueError("Unsupported Processing video segment settings")
    imported_trials = set(draft["segments"])
    if not imported_trials <= set(current["trial_ids"]):
        raise ValueError("Processing setup contains trials absent from this session; load matching Data")
    if not set(draft["sources"]) <= {trial.split("_", 1)[0] for trial in current["trial_ids"]}:
        raise ValueError("Processing setup video links belong to different experiments")
    resolved = {}
    for old, expected in payload["video_identities"].items():
        digest = expected.get("sha256", "")
        if (not isinstance(digest, str) or len(digest) != 64
                or any(c not in "0123456789abcdef" for c in digest)
                or not expected.get("timeline")):
            raise ValueError("Processing setup has an invalid video identity")
        candidates = [*current["video_segments"]["sources"].values(), expected["path"],
                      str(path.parent / Path(expected["path"]).name)]
        for candidate in dict.fromkeys(candidates):
            if not candidate or not Path(candidate).is_file():
                continue
            observed = inspect_video(candidate)
            if (observed.get("sha256"), observed.get("timeline")) == (
                    expected.get("sha256"), expected.get("timeline")):
                resolved[old] = observed
                break
        if old not in resolved:
            raise ValueError(f"Matching video unavailable: {Path(expected['path']).name}. "
                             "Link its matching copy in Processing, then load this setup again")
    rebuilt = {"schema": 2, "sources": {}, "segments": {}}
    for series, source in draft["sources"].items():
        rebuilt["sources"][series] = resolved[path_key(source)]["path"]
    warnings = []
    if "data_setup" not in state:
        warnings.append("Legacy Processing-only file: Data setup was not included and remains unchanged.")
    for trial, entries in draft["segments"].items():
        for source, bounds in entries.items():
            start = bounds.get("start_s")
            if type(start) not in (int, float) or not 0 <= start <= 3600:
                raise ValueError(f"Invalid Segment start for {trial}")
            if not source:
                rebuilt["segments"].setdefault(trial, {})[""] = deepcopy(bounds)
                continue
            if timing_provider is None:
                raise ValueError("Load aligned IMU Data before restoring video segment mappings")
            video = resolved[path_key(source)]
            record = payload["alignments"][trial][path_key(source)]
            raw = timing_provider(trial)
            try:
                validate_alignment(record, trial_id=trial, video_sha256=video["sha256"],
                                   native_times=raw["native_time_s"], source_sha256=raw["source_sha256"],
                                   require_coverage=False)
            except ValueError as exc:
                reason = str(exc).replace("frozen RUN alignment", "saved setup alignment")
                raise ValueError(f"Cannot restore {trial}: {reason}. Load matching Data and retry") from exc
            if record["segment_start_s"] != start or record["video_source"]["timeline"] != video["timeline"]:
                raise ValueError(f"Segment mapping identity is inconsistent for {trial}")
            if record["status"] != "covered":
                warnings.append(f"{trial}: video does not cover the full trial")
            target = rebuilt["segments"].setdefault(trial, {})
            key = path_key(video["path"])
            if key in target and target[key] != bounds:
                raise ValueError(f"Conflicting video segment mappings for {trial}")
            target[key] = deepcopy(bounds)
    state["video_segments"] = rebuilt
    return state, warnings
