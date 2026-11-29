"""Processing switches never hash/copy RUN evidence on the Qt thread."""

from copy import deepcopy
from dataclasses import replace
from threading import Event, get_ident
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QTimer
from PySide6.QtGui import QStandardItem, QStandardItemModel
from PySide6.QtWidgets import QWidget
from test_shared_video_measurement_invariants import (
    dataset_fixture,
    frozen_alignment,
    retained_run,
)

from cervical_imu_lab.services.analysis_selection import result_semantic_sha256
from cervical_imu_lab.services.shared_video_registry import SharedVideoRegistry
from cervical_imu_lab.ui import processing_video_overlay as module


class _Tab(QWidget):
    def __init__(self, run):
        super().__init__()
        self.result = run
        self.trial = "E1_1"
        self._session_restoring = False
        self.clock = SimpleNamespace(time=0.)
        model = QStandardItemModel(self)
        model.appendRow(QStandardItem("Video mapped trajectory"))
        self.trajectories = SimpleNamespace(
            model=lambda: model, findData=lambda _: 0, _update_summary=lambda: None)
        self.draws = []

    def active_trial_id(self):
        return self.trial

    def _refresh_chain_view_range(self):
        pass

    def _update_frame(self, _time):
        self.draws.append(self.trial)


@pytest.fixture
def setup(qtbot):
    original = retained_run()
    run = replace(original, context={"trial_video_alignments": {
        "E1_1": frozen_alignment(), "E1_2": frozen_alignment(trial="E1_2")}},
        arrays={**original.arrays,
                "trial_native_time::E1_2": original.time_s,
                "trial_native_positions_mm::E1_2": original.positions})
    registry = SharedVideoRegistry()
    for trial in ("E1_1", "E1_2"):
        registry.bind(run.run_id, trial, dataset_fixture(), frozen_alignment(trial=trial))
    tab = _Tab(run)
    qtbot.addWidget(tab)
    overlay = module.ProcessingVideoOverlay(tab)
    yield tab, registry, overlay
    overlay.shutdown()
    if overlay._future is not None:
        qtbot.waitUntil(overlay._future.done, timeout=10000)


def wait_ready(qtbot, overlay):
    qtbot.waitUntil(lambda: overlay.record is not None, timeout=10000)


def test_missing_binding_does_not_hash_or_copy(setup, monkeypatch):
    tab, registry, overlay = setup
    tab.trial = "E3_1"
    def forbidden(*args, **kwargs):
        pytest.fail("Missing video must not touch large RUN evidence")
    monkeypatch.setattr(module, "result_semantic_sha256", forbidden)
    overlay.bind(registry)
    assert overlay._future is None
    assert overlay.record is None


def test_switch_is_responsive_and_late_trial_is_discarded(setup, qtbot, monkeypatch):
    tab, registry, overlay = setup
    entered, release = Event(), Event()
    threads, ticks = [], []
    def slow_hash(run):
        threads.append(get_ident())
        entered.set()
        assert release.wait(8)
        return result_semantic_sha256(run)
    monkeypatch.setattr(module, "result_semantic_sha256", slow_hash)
    timer = QTimer(tab)
    timer.timeout.connect(lambda: ticks.append(1))
    timer.start(10)
    try:
        started = perf_counter()
        overlay.bind(registry)
        assert perf_counter() - started < .5
        qtbot.waitUntil(entered.is_set)
        tab.trial = "E1_2"
        overlay.refresh()
        tab.trial = "missing"
        overlay.refresh()
        qtbot.waitUntil(lambda: len(ticks) >= 3)
        assert threads == [threads[0]] and threads[0] != get_ident()
        release.set()
        qtbot.waitUntil(lambda: overlay._future is None)
        assert overlay.record is None
        assert not registry.comparisons  # The stale job published no evidence.
        assert not tab.draws[1:]
    finally:
        release.set()


def test_reuses_one_private_snapshot_and_exact_cached_curves(setup, qtbot, monkeypatch):
    tab, registry, overlay = setup
    digests = []
    def counted(run):
        with pytest.raises(ValueError):
            run.positions.setflags(write=True)
        value = result_semantic_sha256(run)
        digests.append(value)
        return value
    monkeypatch.setattr(module, "result_semantic_sha256", counted)
    expected = registry.compare(tab.result, "E1_1", branch_id="causal_vqf",
                                run_sha256=result_semantic_sha256(tab.result))
    overlay.bind(registry)
    wait_ready(qtbot, overlay)
    assert overlay.record == expected
    first_curve = overlay.curve
    tab.trial = "E1_2"
    overlay.refresh()
    wait_ready(qtbot, overlay)
    assert overlay.record["binding"]["trial_id"] == "E1_2"
    tab.trial = "E1_1"
    overlay.refresh()
    assert overlay.curve is first_curve  # No job, hashing, or array copies.
    assert overlay._future is None
    assert len(digests) == 1
    registry.notify_changed()
    assert overlay.curve is first_curve
    assert len(digests) == 1


def test_rapid_switches_coalesce_to_latest_bound_trial(setup, qtbot, monkeypatch):
    tab, registry, overlay = setup
    entered, release = Event(), Event()
    original = module._RunSnapshot.prepare
    trials = []
    def delayed(self, registry, trial, restoring):
        trials.append(trial)
        result = original(self, registry, trial, restoring)
        if len(trials) == 1:
            entered.set()
            assert release.wait(8)
        return result
    monkeypatch.setattr(module._RunSnapshot, "prepare", delayed)
    try:
        overlay.bind(registry)
        qtbot.waitUntil(entered.is_set)
        for trial in ("E1_2", "E1_1", "E1_2"):
            tab.trial = trial
            overlay.refresh()
        release.set()
        wait_ready(qtbot, overlay)
        assert trials == ["E1_1", "E1_2"]
        assert overlay.record["binding"]["trial_id"] == "E1_2"
        assert len(registry.comparisons) == 1
    finally:
        release.set()


def test_reinstalled_mutated_result_is_reverified(setup, qtbot):
    tab, registry, overlay = setup
    overlay.bind(registry)
    wait_ready(qtbot, overlay)
    before = overlay._snapshot.digest
    # Frozen dataclasses alone do not freeze nested arrays; set_result must
    # reset even when the caller reuses the same Python object and RUN id.
    tab.result.positions[0, 0, 0] += 2
    overlay.reset_result()
    overlay.refresh()
    wait_ready(qtbot, overlay)
    assert before != overlay._snapshot.digest
    assert len(registry.comparisons) == 2


def test_changed_alignment_discards_pending_record(setup, qtbot, monkeypatch):
    tab, registry, overlay = setup
    entered, release = Event(), Event()
    original = module._RunSnapshot.prepare
    def delayed(self, *args):
        result = original(self, *args)
        entered.set()
        assert release.wait(8)
        return result
    monkeypatch.setattr(module._RunSnapshot, "prepare", delayed)
    try:
        overlay.bind(registry)
        qtbot.waitUntil(entered.is_set)
        registry.invalidate(tab.result.run_id, tab.trial)
        release.set()
        qtbot.waitUntil(lambda: overlay._future is None)
        assert overlay.record is None
        assert not registry.comparisons
    finally:
        release.set()


def test_restore_does_not_calculate_or_publish(setup, qtbot, monkeypatch):
    import cervical_imu_lab.video.shared_comparison as calculation

    tab, registry, overlay = setup
    tab._session_restoring = True
    before = deepcopy(registry.to_dict())
    def forbidden(*args, **kwargs):
        pytest.fail("Restore must not calculate missing comparisons")
    monkeypatch.setattr(calculation, "compare_trial", forbidden)
    original_snapshot = module._RunSnapshot
    monkeypatch.setattr(module, "_RunSnapshot", forbidden)
    overlay.bind(registry)
    overlay.refresh()
    registry.notify_changed()
    assert overlay._future is None
    assert overlay._pending is None
    assert overlay._snapshot is None
    assert "when Processing is opened" in tab.trajectories.model().item(0).toolTip()
    tab._session_restoring = False
    overlay.refresh()  # Incidental post-commit callbacks are still lazy.
    assert overlay._future is None
    monkeypatch.setattr(module, "_RunSnapshot", original_snapshot)
    overlay.activate()
    qtbot.waitUntil(lambda: overlay._future is None)
    assert overlay.record is None
    assert "No saved shared comparison" in tab.trajectories.model().item(0).toolTip()
    assert registry.to_dict() == before


@pytest.mark.parametrize("missing", [False, True])
def test_restored_first_activation_uses_exact_saved_curve_once(setup, qtbot, monkeypatch, missing):
    tab, registry, overlay = setup
    # Include an unavailable observation: display must retain the saved gap.
    registry.bind(tab.result.run_id, tab.trial, dataset_fixture(missing=missing), frozen_alignment())
    digest = result_semantic_sha256(tab.result)
    expected = registry.compare(tab.result, tab.trial, branch_id="causal_vqf", run_sha256=digest)
    from cervical_imu_lab.persistence.canonical_json import cooperative_json_active
    from cervical_imu_lab.services import scientific_identity
    from cervical_imu_lab.services.session_verification import session_verification_scope
    calls = []
    original = module._RunSnapshot._prepare_saved
    def checked(self, *args):
        calls.append(get_ident())
        assert cooperative_json_active()
        return original(self, *args)
    monkeypatch.setattr(module._RunSnapshot, "_prepare_saved", checked)
    with session_verification_scope():
        result_semantic_sha256(tab.result)
        tab._session_restoring = True
        overlay.bind(registry)
        overlay.retain_restored_verification()
    def forbidden(*args, **kwargs):
        pytest.fail("Saved curve must reuse content-checked original identity without whole-RUN freeze")
    monkeypatch.setattr(module, "verified_preview_snapshot", forbidden)
    monkeypatch.setattr(scientific_identity, "_uncached_result_sha256", forbidden)
    before = deepcopy(registry.to_dict())
    tab._session_restoring = False
    overlay.activate()
    wait_ready(qtbot, overlay)
    assert overlay.record == expected
    assert calls == [calls[0]] and calls[0] != get_ident()
    curve = overlay.curve
    np.testing.assert_allclose(curve[1], np.asarray(expected["spatial"]["video_positions_mm"], float),
                               equal_nan=True)
    assert np.isnan(curve[1]).any() == missing
    with pytest.raises(ValueError):
        curve[0].setflags(write=True)
    assert not np.shares_memory(curve[0], tab.result.arrays[f"trial_native_time::{tab.trial}"])
    overlay.activate()
    assert overlay._future is None
    assert overlay.curve is curve
    assert registry.to_dict() == before


def test_readonly_rejects_source_mutation_during_capture(setup, monkeypatch):
    tab, registry, _ = setup
    registry.compare(tab.result, tab.trial, branch_id="causal_vqf",
                     run_sha256=result_semantic_sha256(tab.result))
    original = module._record_curve
    def changed(*args):
        value = original(*args)
        tab.result.arrays[f"trial_native_time::{tab.trial}"][1] += .01
        return value
    monkeypatch.setattr(module, "_record_curve", changed)
    snapshot = module._RunSnapshot(tab.result)
    with pytest.raises(ValueError, match="RUN changed"):
        snapshot.prepare(registry, tab.trial, True)
    assert snapshot.result is None and snapshot.digest is None


def test_readonly_cancellation_during_capture_discards_result(setup, monkeypatch):
    from concurrent.futures import CancelledError
    tab, registry, _ = setup
    registry.compare(tab.result, tab.trial, branch_id="causal_vqf",
                     run_sha256=result_semantic_sha256(tab.result))
    snapshot = module._RunSnapshot(tab.result)
    original = registry.compare
    def cancelled(*args, **kwargs):
        value = original(*args, **kwargs)
        snapshot.cancel.set()
        return value
    monkeypatch.setattr(registry, "compare", cancelled)
    with pytest.raises(CancelledError):
        snapshot.prepare(registry, tab.trial, True)
    assert snapshot.result is None and snapshot.digest is None


def test_readonly_never_substitutes_other_branch(setup):
    tab, registry, _ = setup
    registry.compare(tab.result, tab.trial, branch_id="other-branch",
                     run_sha256=result_semantic_sha256(tab.result))
    with pytest.raises(ValueError, match="No saved shared comparison"):
        module._RunSnapshot(tab.result).prepare(registry, tab.trial, True)


def test_new_result_releases_restored_lazy_state(setup, qtbot):
    tab, registry, overlay = setup
    tab._session_restoring = True
    overlay.bind(registry)
    tab._session_restoring = False
    overlay.reset_result()  # Explicit new completed calculation installation.
    overlay.refresh()
    wait_ready(qtbot, overlay)
    assert registry.comparisons


def test_explicit_binding_change_after_restore_allows_new_comparison(setup, qtbot):
    tab, registry, overlay = setup
    tab._session_restoring = True
    overlay.bind(registry)
    tab._session_restoring = False
    registry.bind(tab.result.run_id, tab.trial, dataset_fixture(missing=True), frozen_alignment())
    assert overlay._future is None
    overlay.activate()
    wait_ready(qtbot, overlay)
    assert registry.comparisons


def test_restored_receipts_do_not_hide_changed_run_content(setup, qtbot):
    from cervical_imu_lab.services.session_verification import session_verification_scope
    tab, registry, overlay = setup
    with session_verification_scope():
        before = result_semantic_sha256(tab.result)
        tab._session_restoring = True
        overlay.bind(registry)
        overlay.retain_restored_verification()
    tab.result.positions[0, 0, 0] += 2
    tab._session_restoring = False
    overlay.activate()
    qtbot.waitUntil(lambda: overlay._future is None)
    assert overlay._snapshot.digest != before
    assert not registry.comparisons


def test_saved_overlay_retries_when_missing_comparison_arrives(setup, qtbot):
    tab, registry, overlay = setup
    tab._session_restoring = True
    overlay.bind(registry)
    tab._session_restoring = False
    overlay.activate()
    qtbot.waitUntil(lambda: overlay._future is None)
    assert overlay.record is None
    expected = registry.compare(tab.result, tab.trial, branch_id="causal_vqf",
                                run_sha256=result_semantic_sha256(tab.result))
    registry.notify_changed()
    wait_ready(qtbot, overlay)
    assert overlay.record == expected


def test_incompatible_alignment_retains_unavailable_evidence(setup, qtbot):
    tab, registry, overlay = setup
    registry.bind(tab.result.run_id, tab.trial, dataset_fixture(), frozen_alignment(start=.2))
    overlay.bind(registry)
    qtbot.waitUntil(lambda: overlay._future is None)
    assert overlay.curve is None
    assert "alignment differs" in tab.trajectories.model().item(0).toolTip()
    assert len(registry.comparisons) == 1
    record = next(iter(registry.comparisons.values()))
    assert "alignment differs" in record["reason"]


@pytest.mark.parametrize("action", ["new-run", "shutdown"])
def test_run_replacement_and_shutdown_reject_late_results(setup, qtbot, monkeypatch, action):
    tab, registry, overlay = setup
    entered, release = Event(), Event()
    original = module._RunSnapshot.prepare
    def delayed(self, *args):
        result = original(self, *args)
        entered.set()
        assert release.wait(8)
        return result
    monkeypatch.setattr(module._RunSnapshot, "prepare", delayed)
    try:
        overlay.bind(registry)
        qtbot.waitUntil(entered.is_set)
        future = overlay._future
        if action == "new-run":
            tab.result = replace(tab.result, run_id="new-without-video")
            overlay.reset_result()
            overlay.refresh()
        else:
            overlay.shutdown()
        release.set()
        qtbot.waitUntil(future.done)
        overlay._poll()
        assert overlay.record is None
        assert not registry.comparisons
    finally:
        release.set()


def test_registry_cache_hit_never_copies_dataset(monkeypatch):
    registry = SharedVideoRegistry()
    run = retained_run()
    registry.bind(run.run_id, "E1_1", dataset_fixture(), frozen_alignment())
    expected = registry.compare(run, "E1_1", run_sha256="r" * 64)
    def forbidden(*args, **kwargs):
        pytest.fail("Cached comparison must not resolve/copy the video dataset")
    monkeypatch.setattr(registry, "resolve", forbidden)
    actual = registry.compare(run, "E1_1", run_sha256="r" * 64)
    assert actual == expected
    actual["binding"]["trial_id"] = "changed"
    assert registry.compare(run, "E1_1", run_sha256="r" * 64) == expected


def frozen_preview(tab, registry, *, missing=False):
    dataset = dataset_fixture(missing=missing)
    tab.result = replace(tab.result, run_id="PREVIEW-frozen-only", context={
        **tab.result.context,
        "processing_video_datasets": {dataset["dataset_sha256"]: dataset},
        "processing_geometry_sources": {tab.trial: {
            "tracking_dataset_sha256": dataset["dataset_sha256"]}},
    })
    # Other RUNs and a different current revision must not become substitutes.
    registry.register_dataset(dataset_fixture(missing=not missing))
    return dataset


@pytest.mark.parametrize("restored", [False, True])
@pytest.mark.parametrize("missing", [False, True])
def test_unbound_preview_uses_own_frozen_evidence(setup, qtbot, tmp_path, restored, missing):
    from cervical_imu_lab.persistence.tracking_bundle import load_tracking_bundle, save_tracking_bundle
    from cervical_imu_lab.video.shared_comparison import compare_trial

    tab, registry, overlay = setup
    dataset = frozen_preview(tab, registry, missing=missing)
    if restored:
        path = tmp_path / "preview.zip"
        save_tracking_bundle({"run": tab.result}, path)
        tab.result = load_tracking_bundle(path)["run"]
    expected = compare_trial(tab.result, tab.trial, dataset, frozen_alignment(), branch_id="causal_vqf")
    before = deepcopy(registry.to_dict())
    digest = result_semantic_sha256(tab.result)
    tab._session_restoring = restored
    overlay.bind(registry)
    if restored:
        assert overlay._future is None
        tab._session_restoring = False
        overlay.activate()
    wait_ready(qtbot, overlay)
    assert tab.trajectories.model().item(0).isEnabled()
    assert "frozen tracking" in tab.trajectories.model().item(0).toolTip()
    assert overlay.record == expected
    np.testing.assert_allclose(overlay.curve[1], np.asarray(expected["spatial"]["video_positions_mm"], float),
                               equal_nan=True)
    assert np.isnan(overlay.curve[1]).any() == missing
    assert result_semantic_sha256(tab.result) == digest
    assert registry.to_dict() == before
    overlay.activate()
    assert overlay._future is None


@pytest.mark.parametrize("problem", ["missing-key", "ambiguous", "wrong-video", "wrong-clock", "corrupt"])
def test_frozen_preview_rejects_invalid_evidence(setup, qtbot, problem):
    tab, registry, overlay = setup
    dataset = frozen_preview(tab, registry)
    context = tab.result.context
    if problem == "missing-key":
        context["processing_geometry_sources"][tab.trial]["tracking_dataset_sha256"] = "missing"
    elif problem == "ambiguous":
        context.pop("processing_geometry_sources")
        other = dataset_fixture(missing=True)
        context["processing_video_datasets"][other["dataset_sha256"]] = other
    elif problem == "wrong-video":
        context["trial_video_alignments"][tab.trial]["video_source"]["sha256"] = "f" * 64
    elif problem == "wrong-clock":
        tab.result.arrays[f"trial_native_time::{tab.trial}"][1] += .01
    else:
        dataset["dataset_sha256"] = "f" * 64
    before = deepcopy(registry.to_dict())
    overlay.bind(registry)
    qtbot.waitUntil(lambda: overlay._future is None)
    assert overlay.record is None and overlay.curve is None
    assert not tab.trajectories.model().item(0).isEnabled()
    assert registry.to_dict() == before


def test_frozen_preview_does_not_resurrect_invalidated_binding(setup, qtbot):
    tab, registry, overlay = setup
    dataset = frozen_preview(tab, registry)
    registry.bind(tab.result.run_id, tab.trial, dataset, frozen_alignment())
    registry.invalidate(tab.result.run_id, tab.trial)
    before = deepcopy(registry.to_dict())
    overlay.bind(registry)
    assert overlay._future is None and overlay.record is None
    assert registry.to_dict() == before


def test_frozen_preview_late_result_is_discarded(setup, qtbot, monkeypatch):
    tab, registry, overlay = setup
    frozen_preview(tab, registry)
    before = deepcopy(registry.to_dict())
    entered, release = Event(), Event()
    original = module._RunSnapshot.prepare

    def delayed(self, *args):
        value = original(self, *args)
        entered.set()
        assert release.wait(8)
        return value

    monkeypatch.setattr(module._RunSnapshot, "prepare", delayed)
    try:
        overlay.bind(registry)
        qtbot.waitUntil(entered.is_set)
        tab.trial = "E3_1"  # No frozen alignment for this different trial.
        overlay.refresh()
        release.set()
        qtbot.waitUntil(lambda: overlay._future is None)
        assert overlay.curve is None and overlay.record is None
        assert registry.to_dict() == before
    finally:
        release.set()
