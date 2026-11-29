"""Frozen Methods video evidence and shared, native-time comparison execution."""

from __future__ import annotations

import json

VIDEO_REFERENCE_NAME = "methods:video_reference"
PRIMARY_METRIC = "median_absolute_start_to_end_angular_disagreement_deg"


class MethodsVideoContext:
    """Worker-owned preparation tied to one exact frozen evidence snapshot."""

    def __init__(self, evidence):
        self.snapshot = next((item for item in evidence.evidence_snapshots
                              if item.name == VIDEO_REFERENCE_NAME), None)
        self.payload = None
        self.prepared = {}

    def payload_for(self, snapshot):
        if snapshot != self.snapshot:
            raise ValueError("Prepared video evidence differs from the frozen study")
        if self.payload is None:
            self.payload = json.loads(snapshot.canonical_json)
        return self.payload

    def resolve(self, snapshot, trial_id):
        self.payload_for(snapshot)
        row = self.payload["trials"][trial_id]
        dataset = _dataset(self.payload, row)
        # Key by owned object identity, never trust a claimed digest to merge
        # legacy embedded datasets. A new study always creates a new context.
        key = id(dataset)
        if key not in self.prepared:
            from cervical_imu_lab.video.shared_comparison import prepare_comparison

            self.prepared[key] = prepare_comparison(dataset, cache_native=True)
        return self.payload, row, dataset, self.prepared[key]


def _dataset(payload, row):
    # Older embedded snapshots remain readable; new snapshots share large MOV
    # datasets by content identity across every trial in the selected cohort.
    return row["dataset"] if "dataset" in row else payload["datasets"][row["dataset_sha256"]]


def validate_video_reference(manifest, retained, *, context=None, processing=None):
    declared = {item.name: item for item in manifest.evidence_snapshots}
    snapshot = declared.get(VIDEO_REFERENCE_NAME)
    if snapshot is None:
        if VIDEO_REFERENCE_NAME in retained:
            raise ValueError("Undeclared video reference cannot affect Methods calculations")
        return
    if retained.get(VIDEO_REFERENCE_NAME) != snapshot:
        raise ValueError("Video reference differs from frozen Methods evidence")
    if context is None:
        context = MethodsVideoContext(manifest)
    payload = context.payload_for(snapshot)
    if (payload.get("schema") != "methods_video_reference.v1"
            or manifest.parent_run is None
            or payload.get("parent_run") != manifest.parent_run.to_dict()
            or payload.get("primary_metric") != PRIMARY_METRIC
            or set(payload.get("trials", {})) != set(manifest.scope.trial_ids)):
        raise ValueError("Video reference must bind the exact RUN and declared Methods cohort")
    parent = declared.get("methods:parent_processing")
    if parent is None:
        raise ValueError("Video comparison requires frozen Processing settings")
    if processing is None:
        processing = json.loads(parent.canonical_json)
    from cervical_imu_lab.video.shared_comparison import _video_endpoint_reference

    for trial_id, row in payload["trials"].items():
        if row["alignment"] != processing.get("trial_video_alignments", {}).get(trial_id):
            raise ValueError(f"{trial_id}: video reference alignment differs from frozen RUN")
        _, _, dataset, prepared = context.resolve(snapshot, trial_id)
        reference = _video_endpoint_reference(dataset, row["alignment"], prepared.tracking,
                                              prepared.draft_views)
        if not reference.get("available") or reference != row["reference"]:
            raise ValueError(f"{trial_id}: compatible video endpoint reference is unavailable or changed")


def compare_methods_native(evidence, trial_id, time_s, positions_mm, sensor_ids, configuration_sha256,
                           *, frame_mode, reference_time_s=None, context=None):
    snapshot = next((item for item in evidence.evidence_snapshots
                     if item.name == VIDEO_REFERENCE_NAME), None)
    if snapshot is None:
        return None
    if context is None:
        payload = json.loads(snapshot.canonical_json)
        row = payload["trials"][trial_id]
        dataset, prepared = _dataset(payload, row), None
    else:
        payload, row, dataset, prepared = context.resolve(snapshot, trial_id)
    from cervical_imu_lab.video.shared_comparison import compare_native_positions

    return compare_native_positions(
        time_s, positions_mm, sensor_ids, dataset, row["alignment"],
        run_id=payload["parent_run"]["name"], run_sha256=payload["parent_run"]["sha256"],
        trial_id=trial_id, configuration_sha256=configuration_sha256,
        frame_mode=frame_mode,
        reference_time_s=reference_time_s,
        _prepared=prepared,
    )
