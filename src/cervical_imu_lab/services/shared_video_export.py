"""Numerical export of the exact shared measurements, not local preview traces."""

import csv
import json
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import numpy as np

from cervical_imu_lab.video.measurement_dataset import validate_dataset
from cervical_imu_lab.video.shared_comparison import validate_comparison


def export_shared_video(dataset, records, directory):
    validate_dataset(dataset)
    records = deepcopy(list(records))
    for record in records:
        validate_comparison(record)
        if record["binding"]["dataset_sha256"] != dataset["dataset_sha256"]:
            raise ValueError("Export comparison and dataset identities differ")
    target = Path(directory) / f"video_measurements_{datetime.now(UTC):%Y%m%dT%H%M%S}_{uuid4().hex[:8]}"
    target.mkdir(parents=True, exist_ok=False)
    tracking = dataset["tracking"]
    (target / "shared_video_measurements.json").write_text(
        json.dumps({"dataset": dataset, "comparisons": records}, indent=2, allow_nan=False), encoding="utf-8")
    # Keep original samples and missingness; no fitted times or display filtering.
    with (target / "holder_tracking.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["frame_index", "video_timestamp_s", "sensor_id", "center_x_px", "center_y_px",
                         "valid", "confidence"])
        for row, frame in enumerate(tracking["frame_indices"]):
            for column, sensor in enumerate(tracking["sensor_ids"]):
                writer.writerow([frame, tracking["timestamps_s"][row], sensor,
                                 *tracking["centers_xy"][row][column], tracking["valid"][row][column],
                                 tracking["confidence"][row][column]])
    arrays = {}
    for key, value in tracking.items():
        if not isinstance(value, list):
            continue
        dtype = (str if key in {"sensor_ids", "observation_source"} else
                 bool if key in {"valid", "endpoint_observed"} else
                 int if key == "frame_indices" else float)
        arrays[key] = np.asarray(value, dtype=dtype)
    np.savez_compressed(target / "holder_tracking.npz", **arrays)
    if dataset.get("draft_calculations"):
        from cervical_imu_lab.video.draft_predictions import LABEL
        from cervical_imu_lab.video.measurement_dataset import tracking_from_dataset

        (target / "DRAFT_UNREVIEWED_PREDICTIONS.txt").write_text(LABEL, encoding="utf-8")
        view = tracking_from_dataset(dataset)
        np.savez_compressed(target / "draft_calculation_view.npz", endpoints_xy=view.endpoints_xy,
                            centers_xy=view.centers_xy, orientation_rad=view.orientation_rad,
                            calculation_valid=view.valid,
                            draft_inclusion_mask=np.asarray(dataset["draft_calculations"]["inclusion_mask"], bool))
    return target
