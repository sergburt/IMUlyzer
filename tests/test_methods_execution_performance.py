"""Reuse must preserve every numerical value, missing sample and receipt."""

import json
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from test_imu_comparison_runner_bundle import _Adapter, _inventory, _manifest
from test_methods_shared_video_reference import snapshot
from test_shared_video_measurement_invariants import dataset_fixture, frozen_alignment

from cervical_imu_lab.estimation.comparison_runner import (
    AttemptOutput,
    BoundedAttemptCache,
    OfflineComparisonRunner,
    build_attempts,
    freeze_shared_metadata,
)
from cervical_imu_lab.estimation.comparison_specs import EvidenceDigest, canonical_sha256
from cervical_imu_lab.estimation.video_reference import MethodsVideoContext, compare_methods_native


def test_shared_metadata_owned_immutable_and_same_canonical_identity():
    original = {"diagnostics": {"samples": [[1., None], [2., 3.]], "count": np.int64(2)}}
    frozen = freeze_shared_metadata(original)
    first = AttemptOutput({}, {"parent": frozen})
    second = AttemptOutput({}, {"parent": frozen})
    assert first.metadata["parent"] is second.metadata["parent"] is frozen
    expected = {"diagnostics": {"samples": [[1., None], [2., 3.]], "count": 2}}
    assert canonical_sha256(frozen) == canonical_sha256(expected)
    assert json.loads(json.dumps(first.metadata))["parent"] == expected
    original["diagnostics"]["samples"][0][0] = 99
    assert frozen["diagnostics"]["samples"][0][0] == 1.
    with pytest.raises(TypeError):
        frozen["diagnostics"]["count"] = 4
    with pytest.raises(TypeError):
        frozen["diagnostics"]["samples"][0][0] = 4
    for value in (float("nan"), float("inf"), object()):
        with pytest.raises((ValueError, TypeError)):
            freeze_shared_metadata({"bad": value})


def test_attempt_planning_hashes_frozen_evidence_only_once(monkeypatch):
    manifest = _manifest()
    expected = manifest.manifest_sha256
    descriptor = type(manifest).manifest_sha256
    calls = []

    def counted(instance):
        calls.append(1)
        return descriptor.fget(instance)

    monkeypatch.setattr(type(manifest), "manifest_sha256", property(counted))
    attempts = build_attempts(manifest)
    assert len(attempts) == 4 and len(calls) == 1
    assert all(attempt.manifest_sha256 == expected for attempt in attempts)


@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("frame,reference", [
    ("base_translated_gravity_aligned", None), ("base_body_relative", 0.),
    ("base_body_relative", None),
])
def test_video_samples_reused_exactly_and_changed_clock_invalidates(missing, frame, reference, monkeypatch):
    from cervical_imu_lab.video import shared_comparison as shared

    dataset, alignment = dataset_fixture(missing=missing), frozen_alignment()
    evidence = SimpleNamespace(evidence_snapshots=(snapshot(
        EvidenceDigest("RUN-test", "d" * 64), dataset, alignment),))
    context = MethodsVideoContext(evidence)
    ids = tuple(f"S{i}" for i in range(1, 9))
    time = np.array([2., 2.1, 2.2])
    positions = np.zeros((3, 8, 3))
    positions[..., 1] = np.arange(8)[None, :] * 20
    original_view = shared.trial_tracking_view
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return original_view(*args, **kwargs)

    monkeypatch.setattr(shared, "trial_tracking_view", counted)
    for index in range(3):
        positions[:, 0, 0] = [0, index + 3, index + 6]
        if index == 1:
            positions[1, 0, 0] = np.nan  # IMU validity is never reused from another configuration.
        args = (evidence, "E1_1", time, positions, ids, str(index) * 64)
        kw = dict(frame_mode=frame, reference_time_s=reference)
        expected = compare_methods_native(*args, **kw)
        before = len(calls)
        actual = compare_methods_native(*args, **kw, context=context)
        assert actual == expected  # Includes signed values, missingness and SHA-256.
        if index:
            assert len(calls) == before
    before = len(calls)
    changed = compare_methods_native(evidence, "E1_1", [0., .05, .2], positions, ids,
                                     "f" * 64, frame_mode=frame, reference_time_s=reference,
                                     context=context)
    assert not changed["endpoint"]["available"]
    assert len(calls) == before  # Rejected before sampling, never uses a cached answer.
    before = len(calls)
    other_frame = "base_body_relative" if frame != "base_body_relative" else "base_translated_gravity_aligned"
    compare_methods_native(evidence, "E1_1", time, positions, ids, "f" * 64,
                           frame_mode=other_frame, reference_time_s=0., context=context)
    assert len(calls) > before  # A different frame must prepare fresh video coordinates.
    foreign = SimpleNamespace(evidence_snapshots=(snapshot(
        EvidenceDigest("RUN-other", "a" * 64), dataset, alignment),))
    with pytest.raises(ValueError, match="differs"):
        compare_methods_native(foreign, "E1_1", time, positions, ids, "f" * 64,
                               frame_mode=frame, context=context)


def test_parent_helpers_never_reparse_large_snapshot(monkeypatch):
    from cervical_imu_lab.estimation.corpus_comparison import CorpusComparisonExecutionAdapter

    owner = object.__new__(CorpusComparisonExecutionAdapter)
    owner.evidence = SimpleNamespace(evidence_snapshots=(SimpleNamespace(
        name="methods:parent_processing", canonical_json="must not be read"),))
    owner._geometry_context = {"trials": {"E1_1": {
        "source_sha256": "a" * 64, "sensor_ids": ["S1", "S8"],
        "calibration_diagnostics": {"samples": [1, 2, 3]},
    }}}
    owner._shared_metadata = {}
    prepared = SimpleNamespace(source_sha256="a" * 64,
                               aligned=SimpleNamespace(sensor_ids=("S1", "S8")))
    first = owner._parent_metadata("E1_1", prepared)
    for _ in range(27):
        assert owner._parent_metadata("E1_1", prepared) is first
        assert owner._parent_trial_alignment("E1_1", prepared) is None
    prepared.source_sha256 = "b" * 64
    with pytest.raises(RuntimeError, match="identities differ"):
        owner._parent_trial_evidence("E1_1", prepared)


def test_changed_resolver_cannot_reuse_prepared_study(tmp_path):
    from cervical_imu_lab.estimation.comparison_specs import EvidenceSnapshot
    from cervical_imu_lab.estimation.corpus_comparison import CorpusComparisonExecutionAdapter

    owner = CorpusComparisonExecutionAdapter(repo_root=tmp_path, entries={}, geometry_provider=object())
    owner.evidence.evidence_snapshots = (EvidenceSnapshot("changed", '{"schema":"test.v1"}'),)
    with pytest.raises(ValueError, match="Execution evidence changed"):
        owner.validate_manifest(_manifest())


def test_shared_metadata_saved_and_reopened_without_identity_change(tmp_path):
    from cervical_imu_lab.persistence.comparison_bundle import (
        export_comparison_bundle,
        load_comparison_bundle,
    )

    manifest = _manifest()
    result = OfflineComparisonRunner(_Adapter()).run(manifest, _inventory(manifest))
    shared = freeze_shared_metadata({"rows": [[float(i), None] for i in range(100)]})
    records = tuple(replace(record, output=replace(record.output, metadata={"shared": shared}))
                    for record in result.records)
    result = replace(result, records=records)
    saved = export_comparison_bundle(result, tmp_path / "shared.zip")
    restored = load_comparison_bundle(saved)
    assert [r.output.output_sha256 for r in restored.records] == [r.output.output_sha256 for r in records]
    with pytest.raises(TypeError):
        restored.records[0].output.metadata["shared"]["rows"][0][0] = 9


def test_curve_cached_constants_match_uncached_grid_bit_for_bit(monkeypatch):
    from cervical_imu_lab.estimation import curve

    points = np.array([[0., 0.], [3., 20.], [8., 40.], [13., 60.],
                       [15., 80.], [13., 100.], [8., 120.], [2., 140.]])
    changes = np.random.default_rng(432).normal(0, .25, (7, 8))
    changes[3] = np.nan
    configurations = [(tau, smooth, huber) for tau in (1.5, 3., 6.)
                      for smooth in (0., .2, .5) for huber in (1.5, 3., 6.)]
    actual = [curve.integrate_holder_changes(points, changes / tau, smoothing=smooth,
                                            huber_deg=huber) for tau, smooth, huber in configurations]
    monkeypatch.setattr(curve, "_quadrature_rule", lambda: np.polynomial.legendre.leggauss(8))

    def old_penalty(count):
        difference = np.diff(np.eye(count), n=2, axis=0)
        return difference.T @ difference

    monkeypatch.setattr(curve, "_smoothing_penalty", old_penalty)
    for result, (tau, smooth, huber) in zip(actual, configurations, strict=True):
        expected = curve.integrate_holder_changes(points, changes / tau, smoothing=smooth, huber_deg=huber)
        for left, right in zip(result, expected, strict=True):
            np.testing.assert_array_equal(left, right)


def test_progress_counts_eta_cache_and_cancellation():
    manifest = _manifest()
    cache = BoundedAttemptCache(max_entries=8, max_bytes=4096)
    runner = OfflineComparisonRunner(_Adapter(), cache=cache)
    events, stages = [], []
    result = runner.run(manifest, _inventory(manifest), attempt_progress=lambda *row: events.append(row),
                        progress=lambda *row: stages.append(row))
    assert [row[:2] for row in events] == [(i, 4) for i in range(5)]
    assert all(row[2] is None for row in events[:3])
    assert events[3][2] >= 0 and events[-1][2] == 0
    assert "Validating" in stages[0][1]
    assert any("Attempt 2/4" in row[1] and "halfway" in row[1] for row in stages)
    events.clear()
    runner.run(manifest, _inventory(manifest), attempt_progress=lambda *row: events.append(row))
    assert events[-1][:2] == (4, 4)
    assert all(row[2] is None for row in events)  # Cache hits cannot predict real compute.
    cancelled = OfflineComparisonRunner(_Adapter({("E1_1", "reference"): "cancel"})).run(
        manifest, _inventory(manifest), cancel_event=Event())
    assert cancelled.completed_count == 0 and result.completed_count == 4


def test_ui_elapsed_ticks_without_worker_progress_and_stops(qtbot, monkeypatch):
    from cervical_imu_lab.ui import imu_comparison_workspace as module

    tab = module.ImuComparisonWorkspace(adapter=object(), trials=())
    qtbot.addWidget(tab)
    clock = [100.]
    monkeypatch.setattr(module, "perf_counter", lambda: clock[0])
    tab._execution_started = 0.
    tab._on_attempt_progress(3, 10, 80.)
    assert "1 min 40 s" in tab.timing_label.text()
    assert "3/10" in tab.timing_label.text()
    tab._progress_timer.start(10)
    clock[0] = 120.
    qtbot.waitUntil(lambda: "2 min 00 s" in tab.timing_label.text())
    assert "1 min 00 s" in tab.timing_label.text()
    tab._thread_finished()
    assert not tab._progress_timer.isActive()
    tab.shutdown()


def test_worker_reports_completed_attempts_and_stops_batch_on_cancel(qtbot):
    from cervical_imu_lab.ui.imu_comparison_workspace import _ComparisonWorker

    manifest = _manifest()
    runner = OfflineComparisonRunner(_Adapter())
    job = (runner, manifest, _inventory(manifest), "draft")
    worker = _ComparisonWorker(runner, manifest, _inventory(manifest), jobs=(job, job))
    counts, results, failures = [], [], []
    worker.attemptProgress.connect(lambda *args: counts.append(args))
    worker.failed.connect(lambda *args: failures.append(args))
    worker.completed.connect(lambda *args: results.append(args))
    worker.completed.connect(lambda *_: worker.cancel())
    worker.run()
    assert len(results) == 1 and not failures
    assert counts[0] == (0, 4, -1.) and counts[-1][:2] == (4, 4)
