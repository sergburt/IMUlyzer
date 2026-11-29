"""Offline render audit of the new catalogue against an explicit saved snapshot.

Never touches the desktop application, source archive or session library.
"""

import argparse
import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from threading import Event

import numpy as np

from cervical_imu_lab.persistence.shared_measurements_bundle import load_shared_measurements
from cervical_imu_lab.persistence.tracking_bundle import load_tracking_bundle
from cervical_imu_lab.services.analysis_catalogue import DEFAULT_DISTRIBUTIONS, DEFAULT_TRAJECTORIES
from cervical_imu_lab.services.analysis_selection import make_analysis_specification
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
    parser.add_argument(
        "--redraw-only",
        action="store_true",
        help="Redraw frozen profiles without reopening scientific source archives",
    )
    args = parser.parse_args()
    if args.redraw_only:
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        from cervical_imu_lab.services.analysis_catalogue import NEW_FIGURES
        from cervical_imu_lab.services.analysis_comparison_rendering import draw_comparison

        payload = json.loads((args.output / "profiles.json").read_text(encoding="utf-8"))
        rendered = []
        for figure_id in NEW_FIGURES:
            figure = Figure()
            FigureCanvasAgg(figure)
            draw_comparison(
                figure, figure_id, {"paired_video": payload, "visible_trial_ids": payload["cohort_trial_ids"]}
            )
            output = args.output / (figure_id + "_layout.png")
            figure.savefig(output, dpi=120)
            rendered.append(
                {"id": figure_id, "path": str(output), "sha256": sha256(output.read_bytes()).hexdigest()}
            )
            figure.clear()
        receipt = {
            "run_id": payload["run_id"],
            "source_sha256": payload["source_sha256"],
            "video_sources_sha256": payload["video_sources_sha256"],
            "profiles_sha256": sha256((args.output / "profiles.json").read_bytes()).hexdigest(),
            "rendered": rendered,
            "coverage": {
                b: {
                    d: {
                        "cohort": sum(r["direction"] == d for r in branch["profiles"].values()),
                        "video": sum(
                            r["direction"] == d
                            and bool(np.isfinite(np.asarray(r["video_angle"], float)).any())
                            for r in branch["profiles"].values()
                        ),
                    }
                    for d in ("flexion", "extension")
                }
                for b, branch in payload["branches"].items()
            },
        }
        (args.output / "layout_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        print(json.dumps(receipt["coverage"]), flush=True)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    print("Loading exact saved RUN and Video registry", flush=True)
    run = load_tracking_bundle(args.snapshot / "workspace/history_runs" / args.run_archive)
    registry = SharedVideoRegistry()
    registry.restore(load_shared_measurements(args.snapshot / "shared_video_measurements.zip"))
    bindings = capture_bindings(registry, run.run_id, tuple(run.trial_series))
    analysis = replace(make_analysis_specification(run), video_sources_sha256=binding_identity(bindings))
    cache, service = PreviewCache(), Stage14PublicationService()
    receipt = {
        "run_id": run.run_id,
        "source_sha256": analysis.source_sha256,
        "snapshot": str(args.snapshot),
        "video_sources_sha256": analysis.video_sources_sha256,
        "figures": [],
        "cohort": list(analysis.cohort_trial_ids),
    }
    for figure_id in DEFAULT_TRAJECTORIES + DEFAULT_DISTRIBUTIONS:
        print("Rendering " + figure_id, flush=True)
        figure, spec = prepare_preview(
            service, run, analysis, figure_id, Event(), cache=cache, video_bindings=bindings
        )
        figure.savefig(args.output / (figure_id + ".png"), dpi=120)
        receipt["figures"].append(
            {"id": figure_id, "specification_sha256": spec.sha256, "timings": dict(cache.timings)}
        )
        if figure_id == DEFAULT_TRAJECTORIES[0]:
            payload = json.loads(spec.filters[FILTER_KEY])
            (args.output / "profiles.json").write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
            receipt["coverage"] = {
                b: {
                    direction: {
                        "cohort": sum(r["direction"] == direction for r in branch["profiles"].values()),
                        "video": sum(
                            r["direction"] == direction
                            and bool(np.isfinite(np.asarray(r["video_angle"], float)).any())
                            for r in branch["profiles"].values()
                        ),
                    }
                    for direction in ("flexion", "extension")
                }
                for b, branch in payload["branches"].items()
            }
        figure.clear()
    (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps(receipt["coverage"]), flush=True)


if __name__ == "__main__":
    main()
