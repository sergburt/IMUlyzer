"""Regression for session-load hashing on the Qt thread and repeated dataset work."""

import json
from concurrent.futures import CancelledError
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from threading import Event, get_ident
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QTimer
from test_shared_video_measurement_invariants import dataset_fixture, frozen_alignment

from cervical_imu_lab.estimation.comparison_specs import EvidenceDigest, EvidenceSnapshot
from cervical_imu_lab.persistence.hashing import cancellable_hashing, canonical_json, hash_object
from cervical_imu_lab.services import TrialRecord
from cervical_imu_lab.services.methods_video_preparation import ReferencePreparation
from cervical_imu_lab.services.shared_video_registry import SharedVideoRegistry
from cervical_imu_lab.ui.imu_comparison_workspace import ImuComparisonWorkspace
from cervical_imu_lab.video.shared_comparison import video_endpoint_reference


@pytest.fixture
def prepared_tab(qtbot):
    tab = ImuComparisonWorkspace(adapter=object(), trials=(TrialRecord("E1_1", "E1", "E-to-F", 0.2, 10.0),))
    qtbot.addWidget(tab)
    dataset, alignment = dataset_fixture(), frozen_alignment()
    source = SimpleNamespace(run_id="RUN-test", context={"trial_video_alignments": {"E1_1": alignment}})
    tab.current_parent_source = lambda: source
    tab.current_parent_run = lambda: EvidenceDigest("RUN-test", "d" * 64)
    registry = SharedVideoRegistry()
    registry.bind(source.run_id, "E1_1", dataset, alignment)
    tab.set_shared_video_registry(registry)
    yield tab, registry, source
    tab.shutdown()


def test_restore_availability_never_copies_hashes_or_calculates_tracking(prepared_tab, monkeypatch):
    tab, registry, _ = prepared_tab
    from cervical_imu_lab.video import measurement_dataset

    def forbidden(*_args, **_kwargs):
        raise AssertionError("Large evidence work was attempted on the GUI thread")

    monkeypatch.setattr(measurement_dataset, "validate_dataset", forbidden)
    monkeypatch.setattr(registry, "resolve", forbidden)
    for _ in range(25):
        tab._invalidate_manifest()  # Exact repeated restore/family-choice path from the live stack.
    assert tab.comparison_reference_combo.model().item(1).isEnabled()
    assert tab._video_reference_loader.future is None
    assert tab._video_reference_loader.pending is None
    assert tab._video_reference_snapshot() is None


def test_selected_reference_does_not_block_qt_and_refreshes_coalesce(prepared_tab, qtbot, monkeypatch):
    tab, _, _ = prepared_tab
    started, release = Event(), Event()
    gui_thread = get_ident()
    original = ReferencePreparation.run
    calls = []

    def delayed(job):
        calls.append(get_ident())
        started.set()
        assert release.wait(5)
        return original(job)

    monkeypatch.setattr(ReferencePreparation, "run", delayed)
    tab.comparison_reference_combo.setCurrentIndex(1)
    for _ in range(10):
        tab._invalidate_manifest()
    assert tab._video_reference_loader.future is None  # No job inside constructor/restore.
    with pytest.raises(ValueError, match="background"):
        tab._video_reference_snapshot()
    ticks = []
    timer = QTimer(tab)
    timer.setInterval(10)
    timer.timeout.connect(lambda: ticks.append(1))
    timer.start()
    try:
        qtbot.waitUntil(started.is_set, timeout=2000)
        qtbot.waitUntil(lambda: len(ticks) >= 8, timeout=2000)
        for _ in range(10):
            tab.refresh_video_reference()
    finally:
        release.set()
        timer.stop()
    qtbot.waitUntil(lambda: tab._video_reference_loader.result is not None, timeout=5000)
    assert len(calls) == 1 and calls[0] != gui_thread
    frozen = tab._video_reference_snapshot()
    assert tab._video_reference_snapshot() is frozen
    for _ in range(10):
        tab.refresh_video_reference()
    assert len(calls) == 1


def test_changed_binding_discards_even_uncancellable_old_completion(prepared_tab, qtbot, monkeypatch):
    tab, registry, _ = prepared_tab
    started, release = Event(), Event()

    def delayed(_job):
        started.set()
        assert release.wait(5)
        return {}, EvidenceSnapshot("obsolete", '{"schema":"test.v1"}')

    monkeypatch.setattr(ReferencePreparation, "run", delayed)
    tab.comparison_reference_combo.setCurrentIndex(1)
    try:
        qtbot.waitUntil(started.is_set, timeout=2000)
        registry.invalidate("RUN-test", "E1_1")
    finally:
        release.set()
    qtbot.waitUntil(lambda: tab._video_reference_loader.future is None, timeout=5000)
    assert tab._video_reference_loader.result is None
    assert tab.comparison_reference_combo.currentData() == "video_measurement"
    assert not tab.comparison_reference_combo.model().item(1).isEnabled()
    with pytest.raises(ValueError, match="No shared"):
        tab._video_reference_snapshot()


def test_failed_verification_is_cached_not_retried_on_each_refresh(prepared_tab, qtbot, monkeypatch):
    tab, registry, _ = prepared_tab
    from cervical_imu_lab.video import measurement_dataset

    original = measurement_dataset.validate_dataset
    calls = []

    def count(value):
        calls.append(1)
        return original(value)

    monkeypatch.setattr(measurement_dataset, "validate_dataset", count)
    dataset = next(iter(registry.datasets.values()))
    dataset["review"]["status"] = "tampered"  # Same claimed digest must not bypass validation.
    tab.comparison_reference_combo.setCurrentIndex(1)
    qtbot.waitUntil(lambda: tab._video_reference_loader.error is not None, timeout=5000)
    for _ in range(10):
        tab.refresh_video_reference()
    assert len(calls) == 1
    with pytest.raises(ValueError, match="digest mismatch"):
        tab._video_reference_snapshot()


@pytest.mark.parametrize("missing", [False, True])
def test_one_validation_per_dataset_exact_numerics_and_immutable_snapshot(missing, monkeypatch):
    from cervical_imu_lab.video import measurement_dataset

    dataset = dataset_fixture(missing=missing)
    alignments = [frozen_alignment(trial=f"E1_{i}") for i in (1, 2)]
    expected = [video_endpoint_reference(dataset, alignment) for alignment in alignments]
    original = measurement_dataset.validate_dataset
    calls = []

    def count(value):
        calls.append(id(value))
        return original(value)

    monkeypatch.setattr(measurement_dataset, "validate_dataset", count)
    parent = EvidenceDigest("RUN-test", "d" * 64)
    inputs = tuple((f"E1_{i}", dataset, alignment) for i, alignment in enumerate(alignments, 1))
    rows, snapshot = ReferencePreparation(parent, inputs).run()
    assert len(calls) == 1
    assert [rows[trial]["reference"] for trial, *_ in inputs] == expected
    assert rows["E1_1"]["dataset"] is rows["E1_2"]["dataset"]
    payload = json.loads(snapshot.canonical_json)
    assert len(payload["datasets"]) == 1
    assert payload["parent_run"] == parent.to_dict()
    expected_snapshot = EvidenceSnapshot(
        "methods:video_reference",
        json.dumps(
            {
                "schema": "methods_video_reference.v1",
                "parent_run": parent.to_dict(),
                "primary_metric": "median_absolute_start_to_end_angular_disagreement_deg",
                "datasets": {dataset["dataset_sha256"]: dataset},
                "trials": {
                    trial: {
                        "dataset_sha256": dataset["dataset_sha256"],
                        "alignment": alignment,
                        "reference": reference,
                    }
                    for (trial, _, alignment), reference in zip(inputs, expected, strict=True)
                },
            },
            allow_nan=False,
        ),
    )
    assert snapshot.sha256 == expected_snapshot.sha256
    digest = snapshot.sha256
    dataset["review"]["status"] = "later edit"
    assert snapshot.sha256 == digest
    assert rows["E1_1"]["dataset"]["review"]["status"] == "reviewed"


def test_cancellation_and_alignment_checks():
    parent = EvidenceDigest("RUN-test", "d" * 64)
    dataset, alignment = dataset_fixture(), frozen_alignment()
    job = ReferencePreparation(parent, (("E1_1", dataset, alignment),))
    job.cancel.set()
    with pytest.raises(CancelledError):
        job.run()
    alignment["segment_start_s"] += 0.01
    with pytest.raises(ValueError, match="identity|digest"):
        ReferencePreparation(parent, (("E1_1", dataset, alignment),)).run()


def test_missing_endpoint_is_not_approved_as_a_reference():
    parent = EvidenceDigest("RUN-test", "d" * 64)
    dataset = dataset_fixture(missing=True)
    alignment = frozen_alignment(start=0.2)
    assert not video_endpoint_reference(dataset, alignment)["available"]
    with pytest.raises(ValueError, match="incomplete"):
        ReferencePreparation(parent, (("E1_1", dataset, alignment),)).run()


def test_prepared_draft_reference_uses_identical_missingness_and_provenance():
    from cervical_imu_lab.video.measurement_dataset import with_draft_predictions

    parent = EvidenceDigest("RUN-test", "d" * 64)
    dataset = with_draft_predictions(dataset_fixture(missing=True), enabled=True, image_size_wh=(1000, 1000))
    alignment = frozen_alignment()
    expected = video_endpoint_reference(dataset, alignment)
    rows, _ = ReferencePreparation(parent, (("E1_1", dataset, alignment),)).run()
    assert rows["E1_1"]["reference"] == expected


def test_shutdown_cancels_queued_preparation_and_unsubscribes(prepared_tab):
    tab, registry, _ = prepared_tab
    tab.comparison_reference_combo.setCurrentIndex(1)
    tab.shutdown()
    assert tab._video_reference_loader.stopped
    assert tab._video_reference_loader.pending is None
    assert not tab._video_reference_loader.timer.isActive()
    assert tab._shared_video_reference_updated not in registry._listeners


def test_scoped_hashing_keeps_historical_canonical_bytes_and_can_cancel():
    class Choice(Enum):
        ONE = "one"

    @dataclass
    class Container:
        value: object

    values = [
        {"unicode": "α °", "float": [-0.0, 1e-20, 1e30], "ints": [1, True, None]},
        {2: "two", 1: Container((np.float64(2.1), Path("sample"), Choice.ONE))},
        MappingProxyType({"matrix": np.arange(12).reshape(3, 4), "empty": {}}),
        dataset_fixture(missing=True),
    ]
    import hashlib

    for value in values:
        expected = hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()
        with cancellable_hashing(lambda: False):
            assert hash_object(value) == expected
    calls = []

    def cancel():
        calls.append(1)
        return len(calls) > 5

    with cancellable_hashing(cancel), pytest.raises(CancelledError):
        hash_object({"long": [0.5] * 20000})
    assert hash_object({"after": True})  # Scope restored after cancellation.
    for value in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            hash_object({"bad": value})
