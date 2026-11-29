"""Reproducible synthetic benchmark; not a timing claim about the experimental RUNs."""

import json
from threading import Event
from time import perf_counter

import numpy as np

from cervical_imu_lab.services.analysis_selection import make_analysis_specification
from cervical_imu_lab.services.models import EvidenceTier, RunMode, RunResult
from cervical_imu_lab.services.stage14_publication import Stage14PublicationService
from cervical_imu_lab.ui.analysis_preview_job import prepare_preview


def benchmark():
    phase = np.linspace(0, 1, 2001)
    traces = {f"E1_{i}": 30 * np.sin(phase * np.pi / 2) + i / 10 for i in range(1, 23)}
    result = RunResult(
        generation_id=1,
        run_id="analysis-benchmark-v1",
        mode=RunMode.COMMITTED,
        evidence_tier=EvidenceTier.EXPLORATORY,
        algorithm_name="Synthetic benchmark",
        algorithm_version="1",
        frame="body-relative external sensor centres",
        position_unit="mm",
        angle_unit="deg",
        time_s=phase,
        positions=np.zeros((len(phase), 8, 3)),
        orientations_deg=np.zeros((len(phase), 8)),
        signal_series={},
        trial_series=traces,
        metrics={},
        parameters={},
        arrays={"phase_fraction": phase},
        diagnostics={"per_trial_summary": {name: {"series": "E1", "direction": "E-to-F"} for name in traces}},
        source_hashes={"synthetic": "a" * 64},
    )
    analysis, service = make_analysis_specification(result), Stage14PublicationService()
    try:
        from cervical_imu_lab.services.preview_snapshot import PreviewCache

        cache = PreviewCache()
        options = {"cache": cache}
    except ImportError:
        options = {}
    timings = []
    for _ in range(3):
        start = perf_counter()
        figure, spec = prepare_preview(
            service, result, analysis, "external_angle_overlay_total", Event(), **options
        )
        prepared = perf_counter()
        figure.canvas.draw()
        timings.append({"prepare_s": prepared - start, "draw_s": perf_counter() - prepared})
        figure.clear()
    return {
        "fixture": "22 synthetic trials, 2001 full-resolution samples",
        "source": analysis.source_sha256,
        "figure_data": spec.figure_data_sha256,
        "timings": timings,
    }


if __name__ == "__main__":
    print(json.dumps(benchmark(), indent=2))
