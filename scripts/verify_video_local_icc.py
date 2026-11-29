"""Read-only saved-RUN/revision replay; create a new A27 diagnostic export."""

import argparse
import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from threading import Event

from cervical_imu_lab.persistence.shared_measurements_bundle import load_shared_measurements
from cervical_imu_lab.persistence.tracking_bundle import load_tracking_bundle
from cervical_imu_lab.services.analysis_selection import make_analysis_specification
from cervical_imu_lab.services.paired_video_boxplots import (
    FILTER_KEY,
    binding_identity,
    build_video_payload,
    capture_bindings,
)
from cervical_imu_lab.services.preview_snapshot import verified_preview_snapshot
from cervical_imu_lab.services.shared_video_registry import SharedVideoRegistry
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
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    hashes = {str(p): sha256(p.read_bytes()).hexdigest() for p in (args.run, args.registry)}
    registry = SharedVideoRegistry()
    registry.restore(load_shared_measurements(args.registry))
    run = load_tracking_bundle(args.run)
    print("Loaded exact saved RUN and Video registry", flush=True)
    cancel = Event()
    with verified_preview_snapshot(run, cancel) as snapshot:
        bindings = capture_bindings(registry, run.run_id, run.trial_series)
        analysis = replace(
            make_analysis_specification(snapshot), video_sources_sha256=binding_identity(bindings)
        )
        payload = build_video_payload(snapshot, analysis, bindings, cancel, include_profiles=True)
        service = Stage14PublicationService()
        spec = service.build_specification(
            figure_id="supplementary_spatial_profile_icc",
            result=snapshot,
            capstone=None,
            video_role=APPROVED_VIDEO_ROLES[0],
            evidence_class=APPROVED_EVIDENCE_CLASSES[0],
            independence=APPROVED_INDEPENDENCE_DECLARATIONS[0],
            inferential_unit=CLEAN_INFERENTIAL_UNIT,
            designation=APPROVED_DESIGNATIONS[0],
            limitations=REQUIRED_CLEAN_LIMITATIONS,
            filters={**analysis.to_filters(), FILTER_KEY: json.dumps(payload, allow_nan=False)},
        )
        data = service.figure_data(snapshot, spec.figure_id, filters=spec.filters)
        rows = data["branches"]["primary"]["icc"]
        summary = [
            {
                k: row[k]
                for k in ("series", "movement", "metric", "trial_ids", "computation", "unavailable_reason")
            }
            for row in rows
            if row["modality"] == "video"
        ]
        assert sum(bool(row["computation"]) for row in summary) == 4
        args.output.mkdir(parents=True, exist_ok=False)
        fig = service.render(snapshot, spec)
        fig.savefig(args.output / "A27.png", dpi=130)
        service.export_figure_bundle(
            snapshot, spec, args.output / "exports", mode=PublicationExportMode.DIAGNOSTIC
        )
        fig.clear()
    assert hashes == {str(p): sha256(p.read_bytes()).hexdigest() for p in (args.run, args.registry)}
    (args.output / "verification.json").write_text(
        json.dumps({"input_sha256": hashes, "video_icc": summary}, indent=2), encoding="utf-8"
    )
    for row in summary:
        if row["computation"]:
            print(row["series"], row["movement"], row["metric"], row["computation"]["estimate"], flush=True)


if __name__ == "__main__":
    main()
