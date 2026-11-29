"""Deterministic command-line access to the headless scientific core."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from threading import Event

from cervical_imu_lab.core_adapter import CorpusWorkbenchAdapter
from cervical_imu_lab.domain import AnalysisConfig
from cervical_imu_lab.estimation.pipeline import analyze_corpus, analyze_trial
from cervical_imu_lab.persistence import canonical_json, export_analysis, load_project
from cervical_imu_lab.services import RunMode, RunRequest, ScientificExportService


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cervical-imu-lab-core")
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze = subparsers.add_parser("analyze", help="analyze one Delsys trial")
    analyze.add_argument("trial_csv", type=Path)
    analyze.add_argument("geometry_xlsx", type=Path)
    analyze.add_argument("--output", type=Path, required=True)
    _add_analysis_options(analyze)

    corpus = subparsers.add_parser("corpus", help="analyze a sorted CSV corpus")
    corpus.add_argument("trial_directory", type=Path)
    corpus.add_argument("geometry_xlsx", type=Path)
    corpus.add_argument("--pattern", default="*.csv")
    corpus.add_argument("--output", type=Path, required=True)
    _add_analysis_options(corpus)

    project = subparsers.add_parser("project", help="analyze a saved project JSON")
    project.add_argument("project_json", type=Path)
    project.add_argument("--output", type=Path, required=True)
    project.add_argument("--deterministic", action="store_true")

    audit = subparsers.add_parser(
        "audit", help="run the immutable 22-trial workbench corpus contract"
    )
    audit.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parents[3],
        help="parent IMUlyzer repository containing measurments/",
    )
    audit.add_argument(
        "--output",
        type=Path,
        default=None,
        help="optional directory for the full scientific reproducibility bundle",
    )
    audit.add_argument("--orientation", choices=("auto", "vqf", "fallback"), default="vqf")
    audit.add_argument("--display-samples", type=int, default=401)
    audit.add_argument("--uncertainty-stride", type=int, default=1)
    audit.add_argument("--no-uncertainty", action="store_true")
    audit.add_argument("--reverse-sensor-assignment", action="store_true")
    audit.add_argument("--sweep", action="store_true")
    return parser


def _add_analysis_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--base-sensor", default=None)
    parser.add_argument(
        "--orientation", choices=("auto", "fallback", "vqf"), default="auto"
    )
    parser.add_argument(
        "--reference-frame",
        choices=("base_body_relative", "base_translated_gravity_aligned"),
        default="base_body_relative",
    )
    parser.add_argument("--spline-smoothing", type=float, default=0.2)
    parser.add_argument("--huber-deg", type=float, default=3.0)
    parser.add_argument("--no-uncertainty", action="store_true")
    parser.add_argument("--reverse-sensor-assignment", action="store_true")
    parser.add_argument("--curve-reference", choices=("start", "end"), default="start")
    parser.add_argument("--static-start-s", type=float, default=None)
    parser.add_argument("--static-end-s", type=float, default=None)
    parser.add_argument("--deterministic", action="store_true")


def _config(arguments: argparse.Namespace) -> AnalysisConfig:
    return AnalysisConfig(
        orientation_method=arguments.orientation,
        reverse_sensor_assignment=arguments.reverse_sensor_assignment,
        base_sensor_id=arguments.base_sensor,
        reference_frame_mode=arguments.reference_frame,
        spline_smoothing=arguments.spline_smoothing,
        robust_huber_deg=arguments.huber_deg,
        compute_uncertainty=not arguments.no_uncertainty,
        curve_reference_sample=arguments.curve_reference,
        static_window_start_s=arguments.static_start_s,
        static_window_end_s=arguments.static_end_s,
    )


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        if arguments.command == "analyze":
            analysis = analyze_trial(
                arguments.trial_csv,
                arguments.geometry_xlsx,
                _config(arguments),
                deterministic=arguments.deterministic,
            )
            manifest = export_analysis(analysis, arguments.output)
            payload = _summary(analysis, manifest)
        elif arguments.command == "corpus":
            trials = tuple(sorted(arguments.trial_directory.glob(arguments.pattern)))
            if not trials:
                raise ValueError("corpus pattern matched no CSV files")
            analyses = analyze_corpus(
                trials,
                arguments.geometry_xlsx,
                _config(arguments),
                deterministic=arguments.deterministic,
            )
            payload = {"trial_count": len(analyses), "trials": []}
            for analysis in analyses:
                trial_output = arguments.output / Path(analysis.recording.source_path).stem
                manifest = export_analysis(analysis, trial_output)
                payload["trials"].append(_summary(analysis, manifest))
        elif arguments.command == "project":
            project = load_project(arguments.project_json)
            analyses = analyze_corpus(project, deterministic=arguments.deterministic)
            payload = {"project": project.name, "trial_count": len(analyses), "trials": []}
            for analysis in analyses:
                trial_output = arguments.output / Path(analysis.recording.source_path).stem
                manifest = export_analysis(analysis, trial_output)
                payload["trials"].append(_summary(analysis, manifest))
        else:
            adapter = CorpusWorkbenchAdapter(
                arguments.repo_root,
                app_root=Path(__file__).resolve().parents[2],
            )
            records = tuple(adapter.trial_records())
            parameters = {spec.key: spec.default for spec in adapter.parameter_specs()}
            parameters.update(
                {
                    "orientation_method": arguments.orientation,
                    "preview_phase_samples": arguments.display_samples,
                    "compute_uncertainty": not arguments.no_uncertainty,
                    "reverse_sensor_assignment": arguments.reverse_sensor_assignment,
                    "uncertainty_stride": arguments.uncertainty_stride,
                    "run_smoothing_sweep": arguments.sweep,
                }
            )
            request = RunRequest(
                generation_id=1,
                mode=RunMode.COMMITTED,
                parameters=parameters,
                selected_trials=tuple(record.trial_id for record in records),
                active_trial=records[0].trial_id,
                context={
                    "invocation": "cervical-imu-cli audit",
                    "validation_scope": "all permanent corpus trials",
                },
            )
            last_progress = -1

            def progress(value: float, message: str) -> None:
                nonlocal last_progress
                percent = round(100 * value)
                if percent != last_progress:
                    print(f"[{percent:3d}%] {message}", file=sys.stderr, flush=True)
                    last_progress = percent

            result = adapter.compute(request, Event(), progress)
            exported: list[str] = []
            if arguments.output is not None:
                receipt = ScientificExportService().export_bundle(result, arguments.output)
                exported = [str(path) for path in receipt.files]
            payload = {
                "run_id": result.run_id,
                "evidence_tier": result.evidence_tier.value,
                "algorithm": result.algorithm_name,
                "algorithm_version": result.algorithm_version,
                "frame": result.frame,
                "units": {"time": "s", "position": result.position_unit, "angle": result.angle_unit},
                "metrics": dict(result.metrics),
                "warnings": list(result.warnings),
                "source_hashes": dict(result.source_hashes),
                "per_trial_summary": result.diagnostics["per_trial_summary"],
                "exports": exported,
            }
    except Exception as exc:
        print(canonical_json({"error": type(exc).__name__, "message": str(exc)}), file=sys.stderr)
        return 2
    print(canonical_json(payload))
    return 0


def _summary(analysis, manifest: Path) -> dict[str, object]:
    return {
        "trial": Path(analysis.recording.source_path).name,
        "run_id": analysis.provenance.run_id,
        "accepted": analysis.qc.accepted,
        "orientation_method": analysis.orientation.method,
        "sensor_assignment_mode": analysis.aligned_imu.diagnostics[
            "sensor_assignment_mode"
        ],
        "reference_frame": analysis.spline_curve.diagnostics["reference_frame"],
        "manifest": str(manifest),
    }


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = ["build_parser", "main"]
