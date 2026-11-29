"""A committed batch certifies each exact reviewed interval, not just the active row."""

import json
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import test_analysis_workspace as analysis_fixtures
import test_processing_calibration_scope as scope_fixtures
from test_data_qc_workspace import SOURCE, ReadOnlyAdapter, scope

from cervical_imu_lab.services.calibration_review import CalibrationScope, acceptance_matches_result
from cervical_imu_lab.services.models import RunMode
from cervical_imu_lab.services.run_result_bundle import export_run_result_bundle, load_run_result_bundle
from cervical_imu_lab.ui.calibration_status import trial_calibration_status
from cervical_imu_lab.ui.data_qc_workspace import CalibrationReviewPanel


@pytest.fixture
def panel(qtbot):
    return scope_fixtures.panel.__wrapped__(qtbot)


@pytest.fixture
def batch(panel):
    source = analysis_fixtures.source.__wrapped__()
    contexts = panel.contexts_for_trials({trial: SOURCE for trial in ("E1_1", "E1_2")}, {"x": 1})
    outcomes = {
        trial: {"status": "accepted_reviewed_explicit", "diagnostics": {
            "sensor_ids": ["S1", "S2"], "corrected_gyro_rms_deg_s": [rms, rms],
        }}
        for trial, rms in (("E1_1", .1), ("E1_2", .3))
    }
    return replace(source, parameters={"x": 1}, source_hashes={trial: SOURCE for trial in contexts},
                   context={"calibration": contexts["E1_1"], "calibration_by_trial": contexts},
                   diagnostics={"active_trial": "E1_1", "calibration_status": "accepted_reviewed_explicit",
                                "calibration": outcomes["E1_1"]["diagnostics"],
                                "calibration_by_trial": outcomes})


def review(panel, trial):
    return panel._reviews.get(CalibrationScope("session-1", trial, SOURCE))


def statuses(panel):
    window = SimpleNamespace(
        sessions=SimpleNamespace(record={"session_id": "session-1"}), calibration_tab=panel,
        algorithm_tab=SimpleNamespace(parameter_values=lambda: {"x": 1}),
        project_tab=SimpleNamespace(trial_model=SimpleNamespace(_trials=[
            SimpleNamespace(trial_id=trial, source_sha256=SOURCE, source_path=None)
            for trial in ("E1_1", "E1_2")
        ])), adapter=SimpleNamespace(name="fixture"), ledger=SimpleNamespace(values=lambda: []),
        _session_all_runs={}, current_result=None, _session_facts_cache={},
    )
    return trial_calibration_status(window)


def test_commit_accepts_both_without_switching_row_and_survives_cold_restore(panel, batch, qtbot, tmp_path):
    current = panel._scope
    panel.set_result(batch)
    assert panel._scope == current
    for trial in ("E1_1", "E1_2"):
        assert acceptance_matches_result(review(panel, trial), batch)
        assert statuses(panel)[trial][2] == "confirmed"
    # Exercise the real result serializer plus the session's review serialization.
    saved_reviews = json.loads(json.dumps(panel.capture_reviews()))
    saved_run = export_run_result_bundle(batch, tmp_path / "batch.zip")
    restored_run = load_run_result_bundle(saved_run)
    restored = CalibrationReviewPanel(ReadOnlyAdapter())
    qtbot.addWidget(restored)
    restored.restore_reviews(saved_reviews)
    scope(restored, "E1_2")
    assert statuses(restored)["E1_2"][2] == "pending"
    restored.register_evidence_results({restored_run.run_id: restored_run})
    assert all(item[2] == "confirmed" for item in statuses(restored).values())
    # The non-active row must display its own residual, never the active row's.
    assert restored.sensor_table.item(0, 3).text() == "0.3"
    restored.end_s.setValue(1.1)
    assert statuses(restored)["E1_2"][2] != "confirmed"
    assert statuses(restored)["E1_1"][2] == "confirmed"


@pytest.mark.parametrize("change", ["missing_outcome", "failed", "missing_context", "wrong_trial",
                                   "source", "session", "edited", "config", "rejected"])
def test_commit_does_not_accept_nonmatching_nonactive_trial(panel, batch, change):
    batch = replace(batch, context=deepcopy(batch.context), diagnostics=deepcopy(batch.diagnostics),
                    source_hashes=dict(batch.source_hashes))
    if change == "missing_outcome":
        del batch.diagnostics["calibration_by_trial"]["E1_2"]
    elif change == "failed":
        batch.diagnostics["calibration_by_trial"]["E1_2"]["status"] = "failed"
    elif change == "missing_context":
        del batch.context["calibration_by_trial"]["E1_2"]
    elif change == "wrong_trial":
        batch.context["calibration_by_trial"]["E1_2"] = batch.context["calibration_by_trial"]["E1_1"]
    elif change == "source":
        batch.source_hashes["E1_2"] = "b" * 64
    elif change == "session":
        batch.context["calibration_by_trial"]["E1_2"]["scope"]["session_id"] = "other"
    else:
        old = review(panel, "E1_2")
        updates = {"edited": {"window_s": (.3, 1.0)}, "config": {"config_sha256": "c" * 64},
                   "rejected": {"request": "rejected"}}[change]
        panel._reviews.set(replace(old, **updates))
    panel.set_result(batch)
    assert review(panel, "E1_1").acceptance is not None
    assert review(panel, "E1_2").acceptance is None
    assert statuses(panel)["E1_2"][2] != "confirmed"


def test_preview_and_old_commit_certify_only_active_trial(panel, batch):
    panel.set_result(replace(batch, mode=RunMode.PREVIEW))
    assert review(panel, "E1_1").acceptance is not None
    assert review(panel, "E1_2").acceptance is None
    old = replace(batch, run_id="old", diagnostics={
        key: value for key, value in batch.diagnostics.items() if key != "calibration_by_trial"
    })
    panel.set_result(old)
    assert review(panel, "E1_1").acceptance.result_id == "old"
    assert review(panel, "E1_2").acceptance is None
