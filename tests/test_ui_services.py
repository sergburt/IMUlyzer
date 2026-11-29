from __future__ import annotations

import json
import os
import time
from pathlib import Path
from threading import Event

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from cervical_imu_lab.services import (
    ComputationCancelled,
    DemoWorkbenchAdapter,
    EvidenceTier,
    GenerationJobManager,
    PlaybackClock,
    RunMode,
    RunRequest,
    ScientificExportService,
)


def test_evidence_tier_contract() -> None:
    assert EvidenceTier.SYNTHETIC_VERIFIED.value == "synthetic_verified"
    assert EvidenceTier.CORPUS_REGRESSION_VERIFIED.value == "corpus_regression_verified"
    assert EvidenceTier.VIDEO_REGISTERED.value == "video_registered"


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    app = QApplication.instance() or QApplication([])
    yield app


def _wait_until(qapp: QApplication, predicate, timeout_ms: int = 4000) -> None:
    deadline = time.monotonic() + timeout_ms / 1000.0
    while time.monotonic() < deadline:
        qapp.processEvents()
        if predicate():
            return
        QTest.qWait(8)
    raise AssertionError("condition was not reached before timeout")


def _request(adapter: DemoWorkbenchAdapter, generation: int, mode: RunMode) -> RunRequest:
    trials = tuple(trial.trial_id for trial in adapter.trial_records())
    return RunRequest(
        generation_id=generation,
        mode=mode,
        parameters={spec.key: spec.default for spec in adapter.parameter_specs()},
        selected_trials=trials,
        active_trial=trials[0],
        context={"calibration": {"request": "reviewed_window"}},
    )


def test_demo_adapter_contract_is_deterministic_and_labelled() -> None:
    adapter = DemoWorkbenchAdapter()
    first = adapter.compute(_request(adapter, 4, RunMode.COMMITTED), Event(), lambda *_: None)
    second = adapter.compute(_request(adapter, 4, RunMode.COMMITTED), Event(), lambda *_: None)
    assert first.positions.shape[1:] == (8, 3)
    assert first.orientations_deg.shape == first.positions.shape[:2]
    assert len(first.trial_series) == 22
    assert "S8/C7 body-relative physiological sagittal" in first.frame
    assert first.evidence_tier.value == "demo_internal"
    assert first.context["calibration"]["request"] == "reviewed_window"
    assert first.diagnostics["playback_origin"]["sensor_id"] == "S8"
    assert first.diagnostics["playback_origin"]["sensor_index"] == 0
    assert first.diagnostics["output_coordinate_frame"]["x_positive"] == "anterior"
    assert first.diagnostics["output_coordinate_frame"]["y_positive"] == "cranial/upward"
    np.testing.assert_array_equal(first.positions[:, 0], 0.0)
    assert all(values[-1] < 0.0 for values in first.trial_series.values())
    np.testing.assert_allclose(first.positions, second.positions)
    np.testing.assert_allclose(first.orientations_deg, second.orientations_deg)


class _DelayedAdapter(DemoWorkbenchAdapter):
    def compute(self, request, cancel_event, progress):
        for step in range(30):
            if cancel_event.is_set():
                raise ComputationCancelled("cancelled by replacement")
            time.sleep(0.003)
            progress(step / 40.0, "delayed fixture")
        return super().compute(request, cancel_event, progress)


def test_generation_manager_suppresses_replaced_results(qapp: QApplication) -> None:
    adapter = _DelayedAdapter()
    manager = GenerationJobManager(adapter, max_threads=2)
    results: list[tuple[int, object]] = []
    manager.resultReady.connect(lambda generation, result: results.append((generation, result)))
    first = manager.submit(lambda generation: _request(adapter, generation, RunMode.PREVIEW))
    second = manager.submit(lambda generation: _request(adapter, generation, RunMode.PREVIEW))
    assert second == first + 1
    _wait_until(qapp, lambda: bool(results), timeout_ms=6000)
    assert [generation for generation, _result in results] == [second]
    assert results[0][1].generation_id == second
    assert manager.shutdown(3000)


def test_shared_playback_clock_clamps_and_steps(qapp: QApplication) -> None:
    clock = PlaybackClock(fps=60)
    observed: list[float] = []
    clock.timeChanged.connect(observed.append)
    clock.set_range(2.0, 4.0)
    clock.seek(8.0)
    assert clock.time == 4.0
    clock.step(-0.25)
    assert clock.time == pytest.approx(3.75)
    clock.set_speed(100.0)
    assert clock.speed == 8.0
    clock.set_speed(0.0)
    assert clock.speed == 0.05
    assert observed


def test_scientific_export_requires_commit_and_writes_provenance(tmp_path: Path) -> None:
    adapter = DemoWorkbenchAdapter()
    service = ScientificExportService()
    preview = adapter.compute(_request(adapter, 1, RunMode.PREVIEW), Event(), lambda *_: None)
    with pytest.raises(ValueError, match="commit"):
        service.export_bundle(preview, tmp_path)

    committed = adapter.compute(_request(adapter, 2, RunMode.COMMITTED), Event(), lambda *_: None)
    receipt = service.export_bundle(committed, tmp_path)
    names = {path.name for path in receipt.files}
    manifest = tmp_path / f"{committed.run_id}_provenance.json"
    trajectory = tmp_path / f"{committed.run_id}_trajectory.csv"
    assert manifest.name in names
    assert trajectory.name in names
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    assert payload["run_id"] == committed.run_id
    assert payload["frame"] == committed.frame
    assert payload["evidence_tier"] == "demo_internal"
    assert payload["run_context"]["calibration"]["request"] == "reviewed_window"
    endpoint_csv = tmp_path / f"{committed.run_id}_trial_endpoints.csv"
    assert endpoint_csv.name in names
    assert len(endpoint_csv.read_text(encoding="utf-8").splitlines()) == 23
    displacement_csv = tmp_path / f"{committed.run_id}_sensor_endpoint_displacements.csv"
    assert displacement_csv.name in names
    assert len(displacement_csv.read_text(encoding="utf-8").splitlines()) == 22 * 8 + 1
    trajectory_endpoints_csv = tmp_path / f"{committed.run_id}_trial_trajectory_endpoints.csv"
    assert len(trajectory_endpoints_csv.read_text(encoding="utf-8").splitlines()) == 22 * 2 * 8 + 1
    angle_loto_csv = tmp_path / f"{committed.run_id}_angle_repeatability_loto.csv"
    assert len(angle_loto_csv.read_text(encoding="utf-8").splitlines()) == 22 * committed.time_s.size + 1
    vector_loto_csv = tmp_path / f"{committed.run_id}_sensor_vector_repeatability_loto.csv"
    assert len(vector_loto_csv.read_text(encoding="utf-8").splitlines()) == 22 * 8 + 1
    sensor_phase_csv = tmp_path / f"{committed.run_id}_sensor_phase_repeatability_loto.csv"
    assert (
        len(sensor_phase_csv.read_text(encoding="utf-8").splitlines())
        == 22 * committed.time_s.size * 8 + 1
    )
    icc_summary_csv = tmp_path / f"{committed.run_id}_supplementary_spatial_profile_icc.csv"
    assert len(icc_summary_csv.read_text(encoding="utf-8").splitlines()) == 3 * 2 * 2 + 1
    icc_values_csv = tmp_path / f"{committed.run_id}_supplementary_spatial_profile_icc_values.csv"
    assert len(icc_values_csv.read_text(encoding="utf-8").splitlines()) == 22 * 7 * 2 + 1
    icc_scope_path = tmp_path / f"{committed.run_id}_supplementary_icc_scope.json"
    icc_scope = json.loads(icc_scope_path.read_text(encoding="utf-8"))
    assert icc_scope["computed_estimand"]["coefficient"] == "ICC(A,1) / ICC(2,1)"
    assert icc_scope["corpus_design"]["participant_count"] == 1
    assert any(
        item["quantity"] == "participant-level endpoint external-angle ICC"
        for item in icc_scope["not_estimable_from_this_corpus"]
    )
    assert payload["supplementary_icc"] == icc_scope
    for stem in ("trial_overlay", "flexion_trial_overlay", "extension_trial_overlay"):
        for extension in ("png", "svg", "pdf"):
            assert f"{committed.run_id}_{stem}.{extension}" in names
    for panel in ("flexion", "extension", "combined"):
        for extension in ("png", "svg", "pdf"):
            assert f"{committed.run_id}_{panel}_trial_endpoint_boxplot.{extension}" in names
    for panel in ("flexion", "extension", "combined"):
        for extension in ("png", "svg", "pdf"):
            assert f"{committed.run_id}_{panel}_sensor_endpoint_displacement_boxplot.{extension}" in names
    for stem in (
        "extension_to_flexion_start_end_trajectory_overlay",
        "flexion_to_extension_start_end_trajectory_overlay",
        "phase_resolved_angle_repeatability_disagreement",
        "trial_level_angle_repeatability_rmse",
        "sensor_displacement_vector_repeatability",
        "sensor_by_phase_repeatability_heatmap",
        "supplementary_spatial_profile_icc",
    ):
        for extension in ("png", "svg", "pdf"):
            assert f"{committed.run_id}_{stem}.{extension}" in names

    flexion_svg = tmp_path / f"{committed.run_id}_flexion_trial_overlay.svg"
    extension_svg = tmp_path / f"{committed.run_id}_extension_trial_overlay.svg"
    assert "flexion only" in flexion_svg.read_text(encoding="utf-8")
    assert "n=13" in flexion_svg.read_text(encoding="utf-8")
    assert "extension only" in extension_svg.read_text(encoding="utf-8")
    assert "n=9" in extension_svg.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("direction", "expected_count", "expected_linestyle"),
    (
        ("extension_to_flexion", 13, "-"),
        ("flexion_to_extension", 9, "--"),
    ),
)
def test_direction_overlay_uses_only_its_trials_and_recomputes_median(
    direction: str,
    expected_count: int,
    expected_linestyle: str,
) -> None:
    adapter = DemoWorkbenchAdapter()
    result = adapter.compute(_request(adapter, 3, RunMode.COMMITTED), Event(), lambda *_: None)
    raw_summaries = result.diagnostics["per_trial_summary"]
    names = tuple(
        name
        for name in result.trial_series
        if ScientificExportService._trial_direction(raw_summaries[name]) == direction
    )
    phase = 100.0 * np.asarray(
        result.arrays.get("phase_fraction", np.linspace(0.0, 1.0, result.time_s.size))
    )
    figure = ScientificExportService._trial_overlay_figure(
        result,
        phase,
        raw_summaries,
        {"E1": "#2563EB", "E2": "#EA580C", "E3": "#7C3AED"},
        Figure,
        FigureCanvasAgg,
        Line2D,
        names=names,
        title="direction test",
        direction_filter=direction,
    )

    assert len(names) == expected_count
    axis = figure.axes[0]
    assert len(axis.lines) == expected_count + 1
    assert all(line.get_linestyle() == expected_linestyle for line in axis.lines[:-1])
    np.testing.assert_allclose(
        axis.lines[-1].get_ydata(),
        np.median(np.stack([result.trial_series[name] for name in names]), axis=0),
    )
