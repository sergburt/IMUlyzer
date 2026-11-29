"""Read-only, one-trial 27-cell Methods equivalence/timing benchmark.

Loads the old numerical modules from an explicit Git revision in memory. Does
not open a session, write results, or contact the running application.
"""

from __future__ import annotations

import argparse
import gc
import json
import subprocess
import sys
import types
from pathlib import Path
from threading import Event
from time import perf_counter

from cervical_imu_lab.core_adapter import CorpusWorkbenchAdapter
from cervical_imu_lab.estimation.comparison_runner import build_attempts
from cervical_imu_lab.estimation.comparison_specs import (
    AlgorithmConfiguration,
    AnalysisScope,
    ComparisonFamily,
    ComparisonManifest,
    ComparisonMode,
    EvidenceDigest,
    FunctionalAxisSource,
    FunctionalAxisSpec,
    GyroscopeBiasPolicy,
    OrientationEstimator,
    ReconstructionMode,
    ReconstructionSpec,
    ScopeKind,
    StaticCalibrationSource,
    StaticCalibrationSpec,
    generate_fixed_27_cell_configurations,
)


def old_module(repo, revision, name):
    path = f"local app/src/cervical_imu_lab/estimation/{name}.py"
    source = subprocess.check_output(["git", "show", f"{revision}:{path}"], cwd=repo).decode("utf-8")
    qualified = f"cervical_imu_lab.estimation._benchmark_old_{name}"
    module = types.ModuleType(qualified)
    module.__package__ = "cervical_imu_lab.estimation"
    sys.modules[qualified] = module
    exec(compile(source, f"{revision}:{path}", "exec"), module.__dict__)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-ref", required=True)
    parser.add_argument("--trial", default="E1_1")
    args = parser.parse_args()
    app = Path(__file__).resolve().parents[1]
    corpus = CorpusWorkbenchAdapter(app.parent, app_root=app)
    execution = corpus.comparison_execution_adapter()
    reference = AlgorithmConfiguration(
        orientation=OrientationEstimator.CAUSAL_VQF_6D,
        bias_policy=GyroscopeBiasPolicy.EXTERNAL_STATIC_PREBIAS,
        static_calibration=StaticCalibrationSpec(StaticCalibrationSource.AUTOMATIC_QUIET_WINDOW),
        functional_axis=FunctionalAxisSpec(FunctionalAxisSource.SAME_TRIAL),
        reconstruction=ReconstructionSpec(ReconstructionMode.ROBUST_SPATIAL, .2, 3.),
    )
    sources = corpus.comparison_source_digests((args.trial,))
    sources["common_pipeline"] = execution.common_pipeline_sha256
    manifest = ComparisonManifest(
        family=ComparisonFamily.FIXED_PARAMETER_GRID,
        mode=ComparisonMode.SCIENTIFIC_COMPARABLE,
        scope=AnalysisScope(ScopeKind.CURRENT_TRIAL, (args.trial,)),
        reference=reference, comparators=generate_fixed_27_cell_configurations(reference),
        sources=tuple(EvidenceDigest(name, value) for name, value in sorted(sources.items())),
        code_identity=EvidenceDigest("benchmark_source", corpus.comparison_code_identity()),
    )
    old = old_module(app.parent, args.baseline_ref, "corpus_comparison")
    old.estimate_external_curves = old_module(app.parent, args.baseline_ref, "curve").estimate_external_curves
    old.AttemptOutput = old_module(app.parent, args.baseline_ref, "comparison_runner").AttemptOutput
    baseline = old.CorpusComparisonExecutionAdapter(
        repo_root=execution.repo_root, entries=execution.entries,
        geometry_provider=execution.geometry_provider, evidence=execution.evidence,
        common=execution.common, catalogue_sha256=execution.catalogue_sha256,
    )
    attempts = build_attempts(manifest)
    results = {}
    for label, adapter in (("before", baseline), ("after", execution)):
        adapter.validate_manifest(manifest)
        # Read/align once before timing both executions; this measures repeated
        # calculation, not disk cache warm-up or app startup.
        prepared = adapter._prepare(args.trial)
        hashes, timings = [], []
        for attempt in attempts:
            start = perf_counter()
            output = adapter.execute(attempt, Event(), lambda *_: None)
            timings.append(perf_counter() - start)
            hashes.append(output.output_sha256)
            del output
            print(f"{label}: {attempt.ordinal + 1}/{len(attempts)} · {timings[-1]:.3f} s", flush=True)
        results[label] = dict(seconds=sum(timings), hashes=hashes,
                              native_samples=len(prepared.aligned.time_s))
        gc.collect()
    equal = results["before"]["hashes"] == results["after"]["hashes"]
    print(json.dumps({"trial": args.trial, "attempts": len(attempts),
                      "native_samples": results["after"]["native_samples"],
                      "baseline_ref": args.baseline_ref,
                      "before_s": results["before"]["seconds"],
                      "after_s": results["after"]["seconds"],
                      "all_output_hashes_identical": equal}, indent=2), flush=True)
    if not equal:
        raise SystemExit("Scientific output identity changed")


if __name__ == "__main__":
    main()
