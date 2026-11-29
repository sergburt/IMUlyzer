"""Dedicated 3D input selection must never follow mutable Video selection."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from cervical_imu_lab.ui.video_workbench import VideoTrackingWorkbench
from cervical_imu_lab.video import model3d


def _tab(selected):
    events = []
    workspace = SimpleNamespace(
        selected_tracking_result=lambda: selected,
        refresh_sidecar=lambda: events.append("sidecar"),
        refresh_sources=lambda: events.append("sources"),
        show_frame=lambda *args, **kwargs: events.append("frame"),
    )
    tab = SimpleNamespace(
        _dedicated_model3d_workspace=workspace,
        _analysis_tracking_result=lambda: "other-video-selection",
        _video_sha256="a" * 64,
        _frame_index=12,
        set_model3d_series_context=lambda *args, **kwargs: events.append("context"),
        set_model3d_processing_status=lambda *args, **kwargs: None,
    )
    tab._model3d_tracking_result = lambda: VideoTrackingWorkbench._model3d_tracking_result(tab)
    tab._model3d_registration_payload = lambda: VideoTrackingWorkbench._model3d_registration_payload(tab)
    return tab, workspace, events


def _bundle():
    return SimpleNamespace(
        poses=SimpleNamespace(tracking_result_sha256="selected"),
        mesh=object(), overlap=object(), cad_asset=object(),
        source_video_sha256="a" * 64, bundle_sha256="c" * 64,
    )


def test_selected_3d_revision_never_falls_back_to_video():
    tab, _workspace, _events = _tab("selected")
    assert tab._model3d_tracking_result() == "selected"
    tab._dedicated_model3d_workspace.selected_tracking_result = lambda: None
    assert tab._model3d_tracking_result() is None
    del tab._dedicated_model3d_workspace
    assert tab._model3d_tracking_result() == "other-video-selection"


@pytest.mark.parametrize("selected", [None, "different"])
def test_load_rejects_missing_or_wrong_selected_revision(tmp_path, monkeypatch, selected):
    tab, _workspace, events = _tab(selected)
    monkeypatch.setattr(model3d, "load_model3d_bundle_zip", lambda *args, **kwargs: _bundle())
    monkeypatch.setattr(model3d, "tracking_result_sha256", lambda tracking: tracking)
    with pytest.raises(ValueError, match="exact tracking revision|another holder-tracking result"):
        VideoTrackingWorkbench.load_model3d_sidecar(tab, tmp_path / "sidecar.zip")
    assert not events


def test_load_uses_selected_revision_without_changing_video(tmp_path, monkeypatch):
    tab, _workspace, events = _tab("selected")
    bundle = _bundle()
    monkeypatch.setattr(model3d, "load_model3d_bundle_zip", lambda *args, **kwargs: bundle)
    monkeypatch.setattr(model3d, "tracking_result_sha256", lambda tracking: tracking)
    assert VideoTrackingWorkbench.load_model3d_sidecar(tab, tmp_path / "sidecar.zip") is bundle
    assert tab._analysis_tracking_result() == "other-video-selection"
    assert events == ["context", "sidecar", "frame"]


def test_build_request_uses_dedicated_input_without_activating_video():
    tab, _workspace, events = _tab("selected")
    tab.paired_review = SimpleNamespace(model_viewer=SimpleNamespace(
        cad_registration_payload=lambda: {"step_path": "Holder.step"}))
    payloads = []
    tab._start_model3d_sidecar_build = lambda payload: payloads.append(payload) or False
    tab.model3dSidecarBuildRequested = SimpleNamespace(emit=lambda payload: None)
    tab.statusMessage = SimpleNamespace(emit=lambda text: None)
    VideoTrackingWorkbench.request_model3d_sidecar_build(tab)
    assert payloads[0]["tracking_result"] == "selected"
    assert payloads[0]["write_back_to_tracking_or_imu"] is False
    assert not events


def test_build_rejects_changed_content_under_selected_revision():
    from test_model3d_sources import result

    tracking = result()
    expected = model3d.tracking_result_sha256(tracking)
    tracking.confidence.setflags(write=True)
    tracking.confidence[0, 0] = .25
    messages = []
    tab = SimpleNamespace(
        _active_model3d_worker=None,
        _dedicated_model3d_workspace=SimpleNamespace(
            _selected_hash=expected, _selected_revision="revision-1"),
        _model3d_workflow_request=lambda *_: object(),
        set_model3d_processing_status=messages.append,
        statusMessage=SimpleNamespace(emit=messages.append),
    )
    assert not VideoTrackingWorkbench._start_model3d_sidecar_build(
        tab, {"tracking_result": tracking, "cad_registration": {}})
    assert messages and all("Selected tracking revision changed" in value for value in messages)


def test_publication_boundary_rechecks_content_without_per_frame_hashing(monkeypatch):
    from test_model3d_sources import result
    from cervical_imu_lab.ui.model3d_workspace import Model3DWorkspace

    tracking = result()
    digest = model3d.tracking_result_sha256(tracking)
    bundle = _bundle()
    bundle.poses.tracking_result_sha256 = digest
    workspace = SimpleNamespace(
        video=SimpleNamespace(_model3d_bundle=bundle, _video_sha256="a" * 64),
        _selected_hash=digest, _figure_source={"frozen": "prior sidecar"},
        selected_tracking_result=lambda: tracking,
    )
    workspace._sidecar_matches = lambda **kwargs: Model3DWorkspace._sidecar_matches(workspace, **kwargs)
    assert Model3DWorkspace.figure_source(workspace) == {"frozen": "prior sidecar"}
    tracking.confidence.setflags(write=True)
    tracking.confidence[0, 0] = .25
    assert Model3DWorkspace.figure_source(workspace) is None
    monkeypatch.setattr(model3d, "tracking_result_sha256",
                        lambda *_: (_ for _ in ()).throw(AssertionError("playback rehashed")))
    assert workspace._sidecar_matches()  # Cheap display gate is not a new evidence handoff.


def test_context_routes_to_dedicated_view_not_legacy_paired_activation():
    tab, _workspace, events = _tab("selected")
    tab.paired_review = SimpleNamespace(
        set_model_pose_provider=lambda provider: None,
        set_model_meshes=lambda meshes: None,
        set_model_pose_assumptions_summary=lambda summary: None,
    )
    tab._update_action_state = lambda: None
    VideoTrackingWorkbench.set_model3d_context(tab, object(), source_sha256="a" * 64)
    assert events == ["sidecar", "frame"]
    assert tab._model3d_context_available


@pytest.mark.parametrize("legacy", [False, True])
def test_restore_selects_exact_revision_before_artifact_check(tmp_path, monkeypatch, legacy):
    tab, workspace, events = _tab(None)
    sidecar = tmp_path / "sidecar.zip"
    sidecar.touch()
    tab._source_sha256 = lambda path: "b" * 64

    def restore(state):
        events.append("restore")
        workspace.selected_tracking_result = lambda: state["tracking_sha256"]

    workspace.restore_state = restore
    bundle = _bundle()
    monkeypatch.setattr(model3d, "load_model3d_bundle_zip", lambda *args, **kwargs: bundle)
    monkeypatch.setattr(model3d, "tracking_result_sha256", lambda tracking: tracking)
    descriptor = {"artifact": {"path": "sidecar.zip", "sha256": "b" * 64}}
    if not legacy:
        descriptor["workspace_state"] = {"tracking_sha256": "selected"}
    VideoTrackingWorkbench._restore_model3d_artifact(tab, {"model3d_diagnostic": descriptor},
                                                   session_path=tmp_path / "setup.videosetup.json")
    assert tab._model3d_bundle is bundle
    assert events == ["sources", "restore", "context", "sidecar"]
    assert tab._analysis_tracking_result() == "other-video-selection"


def test_identical_measurements_keep_different_revision_provenance_and_roundtrip(tmp_path):
    from test_video_model3d_sidecar import _asset, _registration, _timeline_kwargs, _tracking

    first = replace(_tracking(), metadata={"tracking_revision": {
        "id": "revision-a", "mode": "forward_only", "inputs_sha256": "d" * 64}})
    second = replace(first, metadata={"tracking_revision": {
        "id": "revision-b", "mode": "forward_backward", "inputs_sha256": "e" * 64}})
    assert model3d.tracking_result_sha256(first) == model3d.tracking_result_sha256(second)
    asset = _asset(tmp_path)

    def poses(result):
        return model3d.build_video_driven_pose_series(
            result, asset, _registration(), source_video_sha256="a" * 64, **_timeline_kwargs())

    a, b = poses(first), poses(second)
    np.testing.assert_array_equal(a.model_matrices, b.model_matrices)
    assert a.pose_series_sha256 != b.pose_series_sha256
    assert a.metadata["tracking_revision_binding"] == "exact_revision"
    model3d.assert_tracking_revision_binding(a, first)
    with pytest.raises(ValueError, match="another exact tracking revision"):
        model3d.assert_tracking_revision_binding(a, second)
    path = tmp_path / "poses.npz"
    model3d.save_video_driven_pose_series_npz(a, path)
    restored = model3d.load_video_driven_pose_series_npz(path)
    assert restored.metadata["tracking_revision_id"] == "revision-a"
    assert restored.pose_series_sha256 == a.pose_series_sha256
    model3d.assert_tracking_revision_binding(restored, first)
    # Old frozen sidecars remain readable, but cannot claim an exact revision.
    legacy = replace(a, metadata={k: v for k, v in a.metadata.items()
                                  if not k.startswith("tracking_revision_")})
    model3d.assert_tracking_revision_binding(legacy, second)


def test_load_rejects_same_numerical_result_but_another_revision(tmp_path, monkeypatch):
    selected = SimpleNamespace(backend_id="tapnext", metadata={"tracking_revision": {
        "id": "revision-b", "mode": "forward_only"}})
    tab, _workspace, events = _tab(selected)
    bundle = _bundle()
    bundle.poses.metadata = {"tracking_revision_id": "revision-a",
                             "tracking_revision_mode": "forward_only",
                             "tracking_revision_binding": "exact_revision"}
    monkeypatch.setattr(model3d, "load_model3d_bundle_zip", lambda *args, **kwargs: bundle)
    monkeypatch.setattr(model3d, "tracking_result_sha256", lambda tracking: "selected")
    with pytest.raises(ValueError, match="another exact tracking revision"):
        VideoTrackingWorkbench.load_model3d_sidecar(tab, tmp_path / "sidecar.zip")
    assert not events
