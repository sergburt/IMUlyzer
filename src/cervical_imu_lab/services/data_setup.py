"""Validation of portable Data drafts; calculated calibration evidence is excluded."""

from cervical_imu_lab.services.calibration_review import CalibrationReview, CalibrationScope

DRAFT_FIELDS = {"window_s", "request", "time_basis", "native_time_origin_s", "thresholds"}


def review_from_draft(trial, row, session_id, config_hash):
    draft = row["calibration"]
    if draft is None:
        return None
    if not isinstance(draft, dict) or set(draft) != DRAFT_FIELDS:
        raise ValueError(f"Invalid Data calibration setup for {trial}; results are not setup")
    return CalibrationReview.from_dict({
        **draft, "schema_version": 1,
        "scope": {"session_id": session_id, "trial_id": trial,
                  "source_sha256": row["source_sha256"]},
        "config_sha256": config_hash, "acceptance": None,
    })


def validate_data_setup(data, current):
    if not isinstance(data, dict) or data.get("schema") != 1 or current is None:
        raise ValueError("Unsupported Data setup; load matching Data first")
    trials = data.get("trials")
    if not isinstance(trials, dict) or not set(trials) <= set(current["trials"]):
        raise ValueError("Data setup contains trials absent from this session")
    selected = data.get("selected_trials")
    if (not isinstance(selected, list) or any(not isinstance(t, str) for t in selected)
            or len(selected) != len(set(selected)) or not set(selected) <= set(trials)):
        raise ValueError("Invalid Data trial inclusion choices")
    if data.get("active_trial") is not None and data["active_trial"] not in trials:
        raise ValueError("Invalid Data active trial")
    if (type(data.get("view_index")) is not int or data["view_index"] not in (0, 1)
            or not isinstance(data.get("sensor"), str)):
        raise ValueError("Invalid Data view choices")
    for trial, row in trials.items():
        if not isinstance(row, dict) or set(row) != {"source_sha256", "calibration"}:
            raise ValueError(f"Invalid Data setup for {trial}")
        CalibrationScope("portable-setup", trial, row["source_sha256"])
        if row["source_sha256"] != current["trials"][trial]["source_sha256"]:
            raise ValueError(f"Data source differs for {trial}; load matching Data and retry")
        review_from_draft(trial, row, "portable-setup", None)
