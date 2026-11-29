"""Resolve reference measurements from the Processing RUN, never the live editor.

Datasets are already owned by the RUN and persisted by its normal bundle format.
Only the small binding is assembled here; worker-side dataset validation remains
mandatory before any numerical use.
"""

from .shared_video_registry import identity

POLICY = "processing-frozen-video-v1"


def has_frozen_video(run):
    context = run.context
    return ("processing_video_datasets" in context
            or context.get("processing_video_policy") == POLICY)


def frozen_video_reference(run, trial):
    context = run.context
    alignment = context.get("trial_video_alignments", {}).get(trial)
    if not alignment:
        raise ValueError("This result has no frozen video alignment for this trial.")
    datasets = context.get("processing_video_datasets", {})
    geometry = context.get("processing_geometry_by_trial", {}).get(trial, {})
    source = context.get("processing_geometry_sources", {}).get(trial, {})
    metadata = geometry.get("metadata", {})
    key = (metadata.get("tracking_dataset_sha256")
           if geometry.get("source_kind") == "video_holder_geometry"
           else source.get("tracking_dataset_sha256"))
    expected_alignment = (metadata if geometry.get("source_kind") == "video_holder_geometry"
                          else source).get("alignment_sha256")
    if expected_alignment and expected_alignment != alignment.get("alignment_sha256"):
        raise ValueError("Frozen video timing differs from the geometry initialization timing.")
    if key is not None:
        dataset = datasets.get(key)
        if dataset is None or dataset.get("dataset_sha256") != key:
            raise ValueError("This result's exact frozen tracking dataset is missing or mismatched.")
    else:
        video_hash = alignment.get("video_source", {}).get("sha256")
        candidates = [(stored_key, value) for stored_key, value in datasets.items()
                      if video_hash and value.get("video_identity", {}).get("sha256") == video_hash]
        if len(candidates) != 1:
            raise ValueError("This result needs one unambiguous frozen tracking dataset for this trial.")
        stored_key, dataset = candidates[0]
        if stored_key != dataset.get("dataset_sha256"):
            raise ValueError("Frozen tracking dataset key differs from its identity.")
    if dataset.get("video_identity", {}).get("sha256") != alignment.get("video_source", {}).get("sha256"):
        raise ValueError("Frozen tracking and alignment refer to different videos.")
    return dataset, alignment


def frozen_video_binding(run, trial):
    from cervical_imu_lab.video.measurement_dataset import json_safe

    dataset, alignment = frozen_video_reference(run, trial)
    alignment = json_safe(alignment)
    binding = {"dataset_sha256": dataset["dataset_sha256"], "alignment": alignment}
    return {"dataset": dataset, "alignment": alignment, "binding_sha256": identity(binding)}


def available_datasets(run, registry):
    """Session revisions plus RUN-owned data; no external file reads on the UI."""
    return {**getattr(registry, "datasets", {}),
            **(run.context.get("processing_video_datasets", {}) if run is not None else {})}


def trial_series(run, trial):
    return str(run.diagnostics.get("per_trial_summary", {}).get(trial, {}).get(
        "series", trial.split("_", 1)[0]))


def comparison_binding(run, trial, dataset):
    """An explicit Analysis override keeps the committed IMU/video time mapping."""
    from cervical_imu_lab.video.measurement_dataset import json_safe

    alignment = run.context.get("trial_video_alignments", {}).get(trial)
    if not alignment:
        raise ValueError("The Processing RUN has no saved video timing for this trial")
    video = dataset.get("video_identity", {})
    original = alignment.get("video_source", {})
    if not video.get("sha256") or video["sha256"] != original.get("sha256"):
        raise ValueError("Selected tracking result belongs to a different source video")
    if video.get("timeline") != original.get("timeline"):
        raise ValueError("Selected tracking result has a different original video timeline")
    alignment = json_safe(alignment)
    binding = {"dataset_sha256": dataset["dataset_sha256"], "alignment": alignment}
    return {"dataset": dataset, "alignment": alignment, "binding_sha256": identity(binding)}
