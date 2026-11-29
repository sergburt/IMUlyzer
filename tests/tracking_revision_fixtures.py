"""Shared tracking inputs, independent of any retired report workspace."""

from test_methods_parent_run import execute
from test_shared_video_measurement_invariants import retained_run
from test_tracking_library import revision
from test_video_trial_initialization import rehash

from cervical_imu_lab.estimation.comparison_specs import EvidenceDigest
from cervical_imu_lab.services.analysis_selection import result_semantic_sha256


def sample():
    dataset = revision()
    profile = dataset["initial_geometry"]["metadata"]["profile"]
    profile.update(
        edge_height_sigma_mm=0.5, center_offset_parallel_sigma_mm=0.2, center_offset_normal_sigma_mm=0.3
    )
    dataset["tracking"]["metadata"]["tracking_revision"]["inputs"] = {
        "reference_frame": 0,
        "initial_edges": [
            {"sensor_id": f"S{i + 1}", "lower_xy": pair[0], "upper_xy": pair[1], "visible": True}
            for i, pair in enumerate(dataset["tracking"]["endpoints_xy"][0])
        ],
        "manual_references": {"2": {"S1": {
            "reviewed_keyframe": True,
            "visible": True,
            "lower_xy": dataset["tracking"]["endpoints_xy"][2][0][0],
            "upper_xy": dataset["tracking"]["endpoints_xy"][2][0][1],
        }}},
    }
    rehash(dataset)
    run = retained_run()
    method = execute(EvidenceDigest(run.run_id, result_semantic_sha256(run)))
    return run, dataset, method
