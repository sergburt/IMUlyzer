"""Completed worker metadata must survive the Video-to-Processing handoff."""

from dataclasses import replace

import pytest
from test_video_processing_handoff import mapped_tab as _mapped_tab
from test_video_session_actions import configure_clock

from cervical_imu_lab.persistence.tracking_bundle import load_tracking_bundle, save_tracking_bundle
from cervical_imu_lab.services.shared_video_registry import SharedVideoRegistry
from cervical_imu_lab.ui.processing_geometry import ProcessingGeometryControls
from cervical_imu_lab.ui.shared_video_controller import geometry_snapshot
from cervical_imu_lab.ui.video_tracking_scope import refresh_scope
from cervical_imu_lab.video.measurement_dataset import json_safe

mapped_tab = _mapped_tab


def test_completed_tracking_and_reopen_accept_unchanged_geometry(mapped_tab, qtbot, monkeypatch, tmp_path):
    tab = mapped_tab
    configure_clock(tab)
    tab.set_shared_video_registry(SharedVideoRegistry())
    tab.tracking_trial_selector.add_check_item("E1_1", "E1_1", checked=True)
    refresh_scope(tab, reset=True)
    backend = next(i for i in range(tab.backend_combo.count())
                   if (tab.backend_combo.itemData(i) or {}).get("id") == "klt")
    tab.backend_combo.setCurrentIndex(backend)
    workers = []
    monkeypatch.setattr(tab._pool, "start", workers.append)
    tab._update_action_state()
    assert tab.start_tracking(), tab.track_button.toolTip()
    failures = []
    workers[0].signals.failed.connect(lambda *args: failures.append(args))
    workers[0].run()
    assert not failures
    result = tab._tracking_result
    assert result is not None
    assert "shared_initial_geometry" not in result.metadata
    frozen_geometry = result.metadata["offline_workbench_run"]["shared_initial_geometry"]
    assert json_safe(frozen_geometry) == geometry_snapshot(tab)
    controls = ProcessingGeometryControls()
    qtbot.addWidget(controls)
    controls.video = tab
    captured = controls.request_datasets()
    assert len(captured) == 1
    dataset = next(iter(captured.values()))
    assert dataset["initial_geometry"] == geometry_snapshot(tab)

    path = save_tracking_bundle(result, tmp_path / "retracked.zip")
    tab._tracking_result = load_tracking_bundle(path)
    assert controls.request_datasets() == captured

    # Compatibility with earlier/direct producers, without borrowing live UI evidence.
    metadata = dict(result.metadata)
    metadata["shared_initial_geometry"] = metadata.pop("offline_workbench_run")["shared_initial_geometry"]
    tab._tracking_result = replace(result, metadata=metadata)
    assert next(iter(controls.request_datasets().values()))["initial_geometry"] == geometry_snapshot(tab)

    tab._tracking_result = result
    for control in (tab.edge_height_mm, tab.offset_normal_mm):
        original = control.value()
        control.setValue(original + 1.)
        with pytest.raises(ValueError, match="mapping/scale changed"):
            controls.request_datasets()
        control.setValue(original)
    reference = tab._annotation_frame_index
    sensor = next(iter(tab._corrections[reference]))
    tab._corrections[reference][sensor]["lower_xy"][0] += 1.
    with pytest.raises(ValueError, match="mapping/scale changed"):
        controls.request_datasets()
    tab._corrections[reference][sensor]["lower_xy"][0] -= 1.

    # Missing provenance must still fail; never synthesize it from today's mapping.
    metadata.pop("shared_initial_geometry")
    tab._tracking_result = replace(result, metadata=metadata)
    with pytest.raises(ValueError, match="mapping/scale changed"):
        controls.request_datasets()

    # A restored partial result must not cap or disable a new, longer tracking job.
    tab._tracking_result = load_tracking_bundle(path)
    restored = tab._tracking_result
    tab.stop_frame_spin.setValue(len(tab._timestamps) - 1)
    assert tab.stop_frame_spin.value() > restored.frame_indices[-1]
    tab._update_action_state()
    assert tab.track_button.isEnabled(), tab.track_button.toolTip()
    assert tab.start_tracking()
    assert workers[-1].start_frame == tab._annotation_frame_index
    assert workers[-1].stop_frame == len(tab._timestamps) - 1
    assert tab._tracking_result is restored  # Starting a job does not rewrite loaded evidence.
    tab._active_worker = None
