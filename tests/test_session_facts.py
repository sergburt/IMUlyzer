"""Scientific readiness derives from matching evidence, never UI labels or activity."""

from __future__ import annotations

import os
from dataclasses import replace
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from test_video_workbench import _matched_tracking_tab

from cervical_imu_lab.services.session_workflow import create_workflow
from cervical_imu_lab.ui.session_facts import (
    _comparison_fact,
    _primary_matches,
    _tracking_matches,
    _video_inputs,
    collect_facts,
)
from threading import Event
from cervical_imu_lab.services import DemoWorkbenchAdapter, RunMode, RunRequest


def _demo_result():
    adapter = DemoWorkbenchAdapter()
    trials = tuple(trial.trial_id for trial in adapter.trial_records())
    return adapter.compute(RunRequest(1, RunMode.COMMITTED,
        {spec.key: spec.default for spec in adapter.parameter_specs()}, trials, trials[0]),
        Event(), lambda *_: None)


def _control(value):
    return SimpleNamespace(
        currentData=lambda: value,
        currentText=lambda: str(value),
        value=lambda: value,
        isChecked=lambda: bool(value),
    )


def test_primary_readiness_rejects_preview_and_changed_inputs():
    result = _demo_result()
    inputs = {
        "parameters": dict(result.parameters),
        "calibration": {"request": None, "window_s": None},
        "selected_trials": list(result.trial_series),
        "active_trial": result.diagnostics["active_trial"],
        "geometry": {},
    }
    assert _primary_matches(result, inputs)[0]
    changed = dict(inputs, parameters={**inputs["parameters"], "new_setting": 512})
    assert not _primary_matches(result, changed)[0]
    assert not _primary_matches(result, dict(inputs, selected_trials=[]))[0]
    assert not _primary_matches(result, dict(inputs, active_trial="other"))[0]
    assert not _primary_matches(result, dict(inputs, calibration={"request": "rejected", "window_s": None}))[
        0
    ]
    assert not _primary_matches(result, dict(inputs, geometry={"source_hashes": {"new_geometry": "new"}}))[0]
    from cervical_imu_lab.services import RunMode

    assert not _primary_matches(replace(result, mode=RunMode.PREVIEW), inputs)[0]


def test_real_tracking_inputs_match_and_display_seek_does_not_change_fingerprint(qtbot, tmp_path):
    tab, _edges, _trial = _matched_tracking_tab(qtbot, tmp_path)
    try:
        inputs = _video_inputs(tab)
        ready, message = _tracking_matches(tab, tab.tracking_result, inputs)
        assert ready, message
        tab.show_frame(7)
        assert _video_inputs(tab) == inputs
        tab.patch_feature_spin.setValue(tab.patch_feature_spin.value() + 1)
        changed = _video_inputs(tab)
        assert changed != inputs
        ready, message = _tracking_matches(tab, tab.tracking_result, changed)
        assert not ready
        assert "tracking" in message.lower()
    finally:
        tab.shutdown()


def test_tracking_manual_draft_cannot_be_saved_as_completed_current_result(qtbot, tmp_path):
    tab, _edges, _trial = _matched_tracking_tab(qtbot, tmp_path)
    try:
        tab._corrections[3] = {
            "S1": {
                "source": "investigator_manual_keyframe_draft",
                "visible": True,
                "lower_xy": [1, 2],
                "upper_xy": [3, 4],
            }
        }
        ready, message = _tracking_matches(tab, tab.tracking_result, _video_inputs(tab))
        assert not ready
        assert "draft" in message
    finally:
        tab.shutdown()


def test_comparison_review_uses_executed_result_and_rejects_partial_results(monkeypatch):
    from cervical_imu_lab.estimation import comparison_runner

    monkeypatch.setattr(comparison_runner, "comparison_result_identity_sha256", lambda result: "identity")
    manifest = SimpleNamespace(manifest_sha256="locked")
    result = SimpleNamespace(
        manifest=manifest, state=SimpleNamespace(value="complete"), completed_count=2, records=(1, 2)
    )
    tab = SimpleNamespace(_manifest=manifest, _result=result, _thread=None,
                          result_matches_parent=lambda value: True, current_parent_run=lambda: None)
    window = SimpleNamespace(imu_comparison_tab=tab)
    assert _comparison_fact(window)["ready"]
    result.state.value = "complete_with_failures_or_missingness"
    assert not _comparison_fact(window)["ready"]
    result.state.value = "complete"
    tab._manifest = None
    assert _comparison_fact(window)["ready"]
    tab.result_matches_parent = lambda value: False
    assert not _comparison_fact(window)["ready"]


def test_video_only_source_does_not_require_unrelated_imu_files(tmp_path):
    video = tmp_path / "source.mp4"
    video.write_bytes(b"test-source")
    window = SimpleNamespace(
        _selected_trials=(),
        project_tab=SimpleNamespace(trial_model=SimpleNamespace(_trials=())),
        video_tracking_tab=SimpleNamespace(video_path=video, _video_sha256="registered-source"),
        sessions=SimpleNamespace(workflow=create_workflow("video")),
        current_result=None,
    )
    facts = collect_facts(window)
    assert facts["project"]["ready"]
    assert set(facts) == {
        "project",
        "calibration",
        "algorithm",
        "analysis",
        "overlay",
        "differences",
        "runs",
        "imu_comparison",
        "video_tracking",
        "model3d",
    }
    assert not {"stage_k", "stage14"} & facts.keys()


def test_strict_completion_detects_video_bytes_changed_after_tracking(qtbot, tmp_path):
    tab, _edges, _trial = _matched_tracking_tab(qtbot, tmp_path)
    window = SimpleNamespace(
        _selected_trials=(),
        project_tab=SimpleNamespace(trial_model=SimpleNamespace(_trials=())),
        video_tracking_tab=tab,
        sessions=SimpleNamespace(workflow=create_workflow("video")),
        current_result=None,
        ledger=SimpleNamespace(values=lambda: ()),
    )
    try:
        normal = collect_facts(window)["video_tracking"]
        strict = collect_facts(window, verify_files=True)["video_tracking"]
        assert normal["ready"] and strict["ready"]
        assert normal["fingerprint"] == strict["fingerprint"]
        with tab.video_path.open("ab") as stream:
            stream.write(b"source content changed after original inference")
        strict = collect_facts(window, verify_files=True)["video_tracking"]
        assert not strict["ready"]
        assert "bytes differ" in strict["detail"]
    finally:
        tab.shutdown()


def test_display_only_preview_preserves_matching_committed_scientific_identity(monkeypatch):
    from cervical_imu_lab.services import DemoWorkbenchAdapter, RunMode, run_result_bundle

    adapter = DemoWorkbenchAdapter()
    committed = _demo_result()
    parameters = dict(committed.parameters)
    window = SimpleNamespace(
        adapter=adapter,
        _selected_trials=tuple(committed.trial_series),
        current_result=committed,
        project_tab=SimpleNamespace(trial_model=SimpleNamespace(_trials=adapter.trial_records())),
        algorithm_tab=SimpleNamespace(
            parameter_values=lambda: dict(parameters),
            active_trial_id=lambda: committed.diagnostics["active_trial"],
        ),
        calibration_tab=SimpleNamespace(run_context=lambda: {}),
        overlay_tab=SimpleNamespace(result=committed),
        differences_tab=SimpleNamespace(result=committed),
        video_tracking_tab=SimpleNamespace(video_path=None, _video_sha256=""),
        sessions=SimpleNamespace(workflow=create_workflow("combined")),
        ledger=SimpleNamespace(values=lambda: (committed,)),
    )
    hash_calls = []
    original_digest = run_result_bundle.run_result_semantic_sha256
    monkeypatch.setattr(
        run_result_bundle,
        "run_result_semantic_sha256",
        lambda result: (hash_calls.append(result.run_id), original_digest(result))[1],
    )
    initial = collect_facts(window)
    assert initial["algorithm"]["ready"]
    assert len(hash_calls) == 1  # Shared immutable result is hashed once across tabs.
    visual = next(spec.key for spec in adapter.parameter_specs() if spec.role == "visualization")
    parameters[visual] = int(parameters[visual]) + 1
    preview = replace(committed, mode=RunMode.PREVIEW, run_id="preview", parameters=dict(parameters))
    window.current_result = window.overlay_tab.result = window.differences_tab.result = preview
    after_display = collect_facts(window)
    for key in ("calibration", "algorithm", "overlay", "differences", "runs"):
        assert after_display[key]["fingerprint"] == initial[key]["fingerprint"], key
    assert after_display["algorithm"]["ready"]
    assert window.current_result is preview  # Scientific reuse never changes UI or promotes the preview.
    scientific = next(spec.key for spec in adapter.parameter_specs() if spec.role == "hyperparameter")
    parameters[scientific] = float(parameters[scientific]) + 0.01
    changed_preview = replace(preview, parameters=dict(parameters))
    window.current_result = changed_preview
    assert not collect_facts(window)["algorithm"]["ready"]


def test_optional_video_change_preserves_imu_project_and_primary_fingerprints(tmp_path):
    from cervical_imu_lab.services import DemoWorkbenchAdapter

    adapter = DemoWorkbenchAdapter()
    committed = _demo_result()
    first = tmp_path / "optional_first.mp4"
    second = tmp_path / "optional_second.mp4"
    first.write_bytes(b"first independent video context")
    second.write_bytes(b"second independent video context")
    video = SimpleNamespace(video_path=first, _video_sha256="first")
    window = SimpleNamespace(
        adapter=adapter,
        _selected_trials=tuple(committed.trial_series),
        current_result=committed,
        project_tab=SimpleNamespace(trial_model=SimpleNamespace(_trials=adapter.trial_records())),
        algorithm_tab=SimpleNamespace(
            parameter_values=lambda: dict(committed.parameters),
            active_trial_id=lambda: committed.diagnostics["active_trial"],
        ),
        calibration_tab=SimpleNamespace(run_context=lambda: {}),
        overlay_tab=SimpleNamespace(result=committed),
        differences_tab=SimpleNamespace(result=committed),
        video_tracking_tab=video,
        sessions=SimpleNamespace(workflow=create_workflow("imu")),
        ledger=SimpleNamespace(values=lambda: (committed,)),
    )
    before = collect_facts(window)
    assert before["project"]["ready"] and before["algorithm"]["ready"]
    video.video_path, video._video_sha256 = second, "second"
    after = collect_facts(window)
    for key in ("project", "calibration", "algorithm", "overlay", "differences", "runs"):
        assert after[key]["fingerprint"] == before[key]["fingerprint"], key
        assert after[key]["ready"] == before[key]["ready"], key


def test_explicit_integrity_check_rereads_bytes_even_if_size_and_mtime_are_preserved(tmp_path):
    import os

    from cervical_imu_lab.ui.session_facts import _file_digest
    window = SimpleNamespace()
    source = tmp_path / "evidence.bin"
    source.write_bytes(b"before")
    stamp = source.stat()
    first = _file_digest(window, "source", source)
    source.write_bytes(b"after!")
    os.utime(source, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert source.stat().st_size == stamp.st_size
    assert _file_digest(window, "source", source) == first  # Polling is deliberately stat-cached.
    assert _file_digest(window, "source", source, force=True) != first
