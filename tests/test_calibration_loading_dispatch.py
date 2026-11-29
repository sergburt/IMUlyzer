"""Loading dispatches raw inspection only; exact review/UI ownership is retained."""

from concurrent.futures import ThreadPoolExecutor
from threading import get_ident

import numpy as np
import pytest
from test_data_qc_workspace import CONFIG, SOURCE, ReadOnlyAdapter

from cervical_imu_lab.ui.data_qc_workspace import CalibrationReviewPanel


@pytest.fixture
def panel(qtbot):
    widget = CalibrationReviewPanel(ReadOnlyAdapter())
    qtbot.addWidget(widget)
    return widget


def worker_dispatch(_label, function, *args, **kwargs):
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(function, *args, **kwargs).result()


def test_raw_inspection_worker_keeps_controls_and_review_on_owner_thread(panel, monkeypatch):
    from cervical_imu_lab.ui import session_load_io

    owner = get_ident()
    inspections, controls, signals = [], [], []
    inspect = panel.adapter.inspect_calibration_input
    restore = panel._restore_current_controls

    def tracked_inspect(trial):
        inspections.append(get_ident())
        return inspect(trial)

    def tracked_controls():
        controls.append(get_ident())
        restore()

    monkeypatch.setattr(session_load_io, "load_data", worker_dispatch)
    monkeypatch.setattr(panel.adapter, "inspect_calibration_input", tracked_inspect)
    monkeypatch.setattr(panel, "_restore_current_controls", tracked_controls)
    panel.sourceChanged.connect(lambda _: signals.append(get_ident()))
    panel.set_scope("session", "E1_1", SOURCE, CONFIG)
    assert len(inspections) == 1 and inspections[0] != owner
    assert controls == signals == [owner]
    assert not panel._raw["valid_mask"][40, 0]
    assert panel.current_review.acceptance is None
    panel.set_scope("session", "E1_1", SOURCE, "b" * 64)
    assert len(inspections) == 1  # Configuration edits do not reread the same source.


@pytest.mark.parametrize("failure", ["source", "timestamps"])
def test_invalid_worker_inspection_keeps_existing_rejection(panel, monkeypatch, failure):
    from cervical_imu_lab.ui import session_load_io

    inspect = panel.adapter.inspect_calibration_input

    def invalid(trial):
        raw = inspect(trial)
        if failure == "source":
            raw["source_sha256"] = "c" * 64
        else:
            raw["native_time_s"] = np.array([1.0, 0.0])
        return raw

    monkeypatch.setattr(session_load_io, "load_data", worker_dispatch)
    monkeypatch.setattr(panel.adapter, "inspect_calibration_input", invalid)
    panel.set_scope("session", "E1_1", SOURCE, CONFIG)
    assert panel._raw is None
    assert ("match" if failure == "source" else "timestamps") in panel._raw_error
    assert panel.current_review.acceptance is None


def test_superseded_inspection_cannot_replace_new_scope(panel, monkeypatch):
    from cervical_imu_lab.ui import session_load_io

    def dispatch(label, function, trial):
        if trial == "E1_1":
            # Simulate a queued owner-thread scope change during worker waiting.
            panel.set_scope("session", "E1_2", SOURCE, CONFIG)
        return worker_dispatch(label, function, trial)

    monkeypatch.setattr(session_load_io, "load_data", dispatch)
    panel.set_scope("session", "E1_1", SOURCE, CONFIG)
    assert panel._scope.trial_id == "E1_2"
    assert panel._raw["trial_id"] == "E1_2"
    assert panel.current_review.scope.trial_id == "E1_2"
