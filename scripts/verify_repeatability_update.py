"""Render/export A21/A22/A26/A27 from a saved RUN and exact frozen Video payload.

Read-only inputs. Creates a new output directory, never overwrites exports.
"""

import argparse
import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from threading import Event

from cervical_imu_lab.persistence.tracking_bundle import load_tracking_bundle
from cervical_imu_lab.services.analysis_catalogue import FIGURE_NUMBERS, REPEATABILITY_VIDEO_IDS
from cervical_imu_lab.services.analysis_selection import make_analysis_specification
from cervical_imu_lab.services.paired_video_boxplots import FILTER_KEY
from cervical_imu_lab.services.preview_snapshot import verified_preview_snapshot
from cervical_imu_lab.services.stage14_publication import (
    APPROVED_DESIGNATIONS,
    APPROVED_EVIDENCE_CLASSES,
    APPROVED_INDEPENDENCE_DECLARATIONS,
    APPROVED_VIDEO_ROLES,
    CLEAN_INFERENTIAL_UNIT,
    REQUIRED_CLEAN_LIMITATIONS,
    PublicationExportMode,
    Stage14PublicationService,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--profiles", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    inputs = {str(p): sha256(p.read_bytes()).hexdigest() for p in (args.run, args.profiles)}
    run = load_tracking_bundle(args.run)
    payload = json.loads(args.profiles.read_text(encoding="utf-8"))
    print("Loaded saved RUN and frozen Video profiles", flush=True)
    with verified_preview_snapshot(run, Event()) as snapshot:
        verify(args, snapshot, payload, inputs)


def verify(args, run, payload, inputs):
    analysis = replace(make_analysis_specification(run), video_sources_sha256=payload["video_sources_sha256"])
    assert analysis.source_sha256 == payload["source_sha256"]
    print("Verified exact saved source", flush=True)
    filters = {**analysis.to_filters(), FILTER_KEY: json.dumps(payload, sort_keys=True, allow_nan=False)}
    args.output.mkdir(parents=True, exist_ok=False)
    service = Stage14PublicationService()
    results = []
    for figure_id in sorted(REPEATABILITY_VIDEO_IDS, key=lambda key: int(FIGURE_NUMBERS[key][1:])):
        spec = service.build_specification(
            figure_id=figure_id,
            result=run,
            capstone=None,
            video_role=APPROVED_VIDEO_ROLES[0],
            evidence_class=APPROVED_EVIDENCE_CLASSES[0],
            independence=APPROVED_INDEPENDENCE_DECLARATIONS[0],
            inferential_unit=CLEAN_INFERENTIAL_UNIT,
            designation=APPROVED_DESIGNATIONS[0],
            limitations=REQUIRED_CLEAN_LIMITATIONS,
            filters=filters,
        )
        figure = service.render(run, spec)
        path = args.output / f"{FIGURE_NUMBERS[figure_id]}.png"
        figure.savefig(path, dpi=140)
        data = service.figure_data(run, figure_id, filters=spec.filters)
        branch = data["branches"]["primary"]
        check = {}
        if "angle_loto" in branch:
            check = {m: sum(r["modality"] == m for r in branch["angle_loto"]) for m in ("imu", "video")}
            assert check == {"imu": 22, "video": 7}
        if "icc" in branch:
            check = {
                "imu_available": sum(
                    r["modality"] == "imu" and bool(r["computation"]) for r in branch["icc"]
                ),
                "video_available": sum(
                    r["modality"] == "video" and bool(r["computation"]) for r in branch["icc"]
                ),
            }
            assert check == {"imu_available": 12, "video_available": 2}
        if "heatmap" in branch:
            check = {d: len(v["pairs"]) for d, v in branch["heatmap"].items()}
            assert check == {"flexion": 4, "extension": 3}
        receipt = service.export_figure_bundle(
            run, spec, args.output / "exports", mode=PublicationExportMode.DIAGNOSTIC
        )
        results.append(
            {
                "figure": figure_id,
                "number": FIGURE_NUMBERS[figure_id],
                "checks": check,
                "preview": str(path),
                "export": str(receipt.directory) if hasattr(receipt, "directory") else str(receipt),
            }
        )
        figure.clear()
        print(FIGURE_NUMBERS[figure_id], check, flush=True)
    assert inputs == {str(p): sha256(p.read_bytes()).hexdigest() for p in (args.run, args.profiles)}
    (args.output / "verification.json").write_text(
        json.dumps({"inputs": inputs, "figures": results}, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
