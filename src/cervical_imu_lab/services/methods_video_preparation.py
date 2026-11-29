"""Worker-only preparation of exact RUN-bound Methods video references."""

import json
from concurrent.futures import CancelledError
from copy import deepcopy
from dataclasses import dataclass, field
from threading import Event

from cervical_imu_lab.estimation.comparison_specs import EvidenceSnapshot
from cervical_imu_lab.persistence.hashing import cancellable_hashing
from cervical_imu_lab.video.shared_comparison import _video_endpoint_reference, prepare_comparison
from cervical_imu_lab.video.trial_alignment import validate_alignment

VIDEO_REFERENCE_NAME = "methods:video_reference"


@dataclass
class ReferencePreparation:
    parent: object
    inputs: tuple
    cancel: Event = field(default_factory=Event)
    progress: str = "Queued"

    def checkpoint(self):
        if self.cancel.is_set():
            raise CancelledError()

    def run(self):
        # No Qt, widget methods, live registry resolution, or writes in this job.
        with cancellable_hashing(self.cancel.is_set):
            prepared, rows = {}, {}
            for index, (trial, dataset, alignment) in enumerate(self.inputs, 1):
                self.checkpoint()
                key = id(dataset)
                if key not in prepared:
                    self.progress = f"Validating video dataset · Trial {index}/{len(self.inputs)}"
                    private = deepcopy(dataset)
                    self.checkpoint()
                    prepared[key] = prepare_comparison(private)
                view = prepared[key]
                self.checkpoint()
                self.progress = f"Preparing video reference · Trial {index}/{len(self.inputs)}"
                validate_alignment(
                    alignment, trial_id=trial, video_sha256=view.dataset["video_identity"]["sha256"]
                )
                reference = _video_endpoint_reference(
                    view.dataset, alignment, view.tracking, view.draft_views
                )
                if not reference.get("available"):
                    raise ValueError(f"{trial}: {reference.get('reason', 'video endpoints unavailable')}")
                rows[trial] = {"dataset": view.dataset, "alignment": alignment, "reference": reference}
            self.checkpoint()
            self.progress = "Freezing video reference evidence"
            payload = {
                "schema": "methods_video_reference.v1",
                "parent_run": self.parent.to_dict(),
                "primary_metric": "median_absolute_start_to_end_angular_disagreement_deg",
                "datasets": {row["dataset"]["dataset_sha256"]: row["dataset"] for row in rows.values()},
                "trials": {
                    trial: {
                        "dataset_sha256": row["dataset"]["dataset_sha256"],
                        "alignment": row["alignment"],
                        "reference": row["reference"],
                    }
                    for trial, row in rows.items()
                },
            }
            snapshot = EvidenceSnapshot(VIDEO_REFERENCE_NAME, json.dumps(payload, allow_nan=False))
            self.checkpoint()
            return rows, snapshot
