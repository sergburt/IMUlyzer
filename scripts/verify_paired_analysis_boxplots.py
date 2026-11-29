"""Offline visual/numerical check against an explicitly supplied saved snapshot.

Does not open or save the running app or alter the session library.
"""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from threading import Event

from cervical_imu_lab.persistence.shared_measurements_bundle import load_shared_measurements
from cervical_imu_lab.persistence.tracking_bundle import load_tracking_bundle
from cervical_imu_lab.services.analysis_selection import make_analysis_specification
from cervical_imu_lab.services.paired_boxplot_rendering import set_connections
from cervical_imu_lab.services.paired_video_boxplots import FILTER_KEY, binding_identity, capture_bindings
from cervical_imu_lab.services.preview_snapshot import PreviewCache
from cervical_imu_lab.services.shared_video_registry import SharedVideoRegistry
from cervical_imu_lab.services.stage14_publication import Stage14PublicationService
from cervical_imu_lab.ui.analysis_preview_job import prepare_preview


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("run_archive")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    print("Loading exact saved RUN", flush=True)
    run = load_tracking_bundle(args.snapshot / "workspace/history_runs" / args.run_archive)
    print("Loading exact saved Video registry", flush=True)
    registry = SharedVideoRegistry()
    registry.restore(load_shared_measurements(args.snapshot / "shared_video_measurements.zip"))
    bindings = capture_bindings(registry, run.run_id, tuple(run.trial_series))
    analysis = replace(make_analysis_specification(run), video_sources_sha256=binding_identity(bindings))
    cache = PreviewCache()
    service = Stage14PublicationService()
    payload = None
    for key in (
        "sensor_displacement_combined",
        "endpoint_angle_combined",
        "trial_angle_rmse",
        "sensor_vector_repeatability",
    ):
        print("Rendering " + key, flush=True)
        figure, spec = prepare_preview(
            service, run, analysis, key, Event(), cache=cache, video_bindings=bindings
        )
        figure.savefig(args.output / (key + ".png"), dpi=120)
        if key == "sensor_displacement_combined":
            set_connections(figure, False)
            figure.savefig(args.output / (key + "_no_lines.png"), dpi=120)
        payload = json.loads(spec.filters[FILTER_KEY])
        figure.clear()
    (args.output / "frozen_video_observations.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8"
    )
    branch = payload["branches"]["primary"]
    print(
        {key: len(branch[key]) for key in ("endpoint", "displacement", "angle_rmse", "vector_repeatability")},
        flush=True,
    )
    print("Missing:", branch["missing"], flush=True)


if __name__ == "__main__":
    main()
