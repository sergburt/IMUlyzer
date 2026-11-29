"""Narrow lifecycle and portable-evidence acceptance for optimized loading."""

import shutil
from threading import Event

import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QMessageBox
from test_workspace_transaction import window  # noqa: F401

from cervical_imu_lab.persistence.session_store import SessionConflictError
from cervical_imu_lab.ui import session_bindings
from cervical_imu_lab.ui.session_load_io import _current


@pytest.mark.parametrize("stage", ["handoff", "install"])
def test_head_advancing_after_preparation_is_rejected_before_commit(window, monkeypatch, stage):  # noqa: F811
    sessions = window.sessions
    session_id = sessions.record["session_id"]
    original_root, original_record = window.centralWidget(), sessions.record
    prepare = sessions._prepare_open
    candidates = []

    def advance_head():
        payload, root, record = sessions.store.load_snapshot(session_id)

        def copy_artifacts(destination):
            for path in root.rglob("*"):
                if path.is_file() and path.name not in ("manifest.json", "payload.json"):
                    target = destination / path.relative_to(root)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(path, target)

        sessions.store.save_snapshot(session_id, payload, copy_artifacts,
                                     expected_revision=record["revision"])
    def advance_after_prepare(*args):
        prepared = prepare(*args)
        candidates.append(prepared[-1].snapshot_lease)
        if stage == "handoff":
            advance_head()
        return prepared

    monkeypatch.setattr(sessions, "_prepare_open", advance_after_prepare)
    if stage == "install":
        restore = session_bindings.restore_workspace

        def advance_after_install(*args, **kwargs):
            result = restore(*args, **kwargs)
            advance_head()
            return result

        monkeypatch.setattr(session_bindings, "restore_workspace", advance_after_install)
    with pytest.raises(SessionConflictError, match="changed"):
        sessions.open(session_id)
    assert window.centralWidget() is original_root
    assert sessions.record is original_record
    assert sessions.store.get_record(session_id)["revision"] == original_record["revision"] + 1
    assert not sessions._loading and not window._session_restoring
    assert candidates and all(not lease.root.exists() for lease in candidates)


@pytest.mark.parametrize("stage", ["prepare", "install"])
def test_reentrant_controls_cancel_retry_other_session_and_close(window, monkeypatch, stage):  # noqa: F811
    sessions = window.sessions
    original_id = sessions.record["session_id"]
    assert sessions.new("Other saved session", "video")
    other_id = sessions.record["session_id"]
    assert sessions.open(original_id)
    original_root, original_lease = window.centralWidget(), sessions._snapshot_lease
    original_jobs = window.jobs
    inventory = sessions.store.list_sessions()
    release = Event()
    observed = []
    monkeypatch.setattr(QMessageBox, "information", lambda *_args: None)

    def attempt_controls():
        observed.append((sessions.open(other_id), sessions.new("Forbidden"), window.close()))
        _current.get().request_cancel()
        release.set()

    with monkeypatch.context() as patch:
        if stage == "prepare":
            def blocked_prepare(*_args):
                assert release.wait(3)
                _current.get().checkpoint()
            patch.setattr(sessions, "_prepare_open", blocked_prepare)
            QTimer.singleShot(20, attempt_controls)
        else:
            def blocked_install(*_args, **_kwargs):
                QTimer.singleShot(0, attempt_controls)
                _current.get().run("Acceptance cancellation gate", lambda: release.wait(3))
            patch.setattr(session_bindings, "restore_workspace", blocked_install)
        assert not sessions.open(other_id)
    assert observed == [(False, False, False)]
    assert window.centralWidget() is original_root and sessions._snapshot_lease is original_lease
    assert sessions.record["session_id"] == original_id
    assert sessions.store.list_sessions() == inventory
    assert sessions.open(other_id)
    assert sessions.record["session_id"] == other_id
    assert window.centralWidget() is not original_root
    # Retired jobs are covered by the dedicated signal test; this sequence
    # verifies the cancellation owner was not accidentally kept active.
    assert window.jobs is not original_jobs
    active_lease = sessions._snapshot_lease
    assert window.close()
    assert sessions._closed and not active_lease.root.exists()


def test_combined_indexed_session_portable_roundtrip_preserves_frozen_evidence(
    window, qtbot, tmp_path, monkeypatch,  # noqa: F811
):
    from dataclasses import replace

    import numpy as np
    from test_session_history import _graph
    from test_video_workbench import _matched_tracking_tab

    from cervical_imu_lab.persistence.session_history import load_session_history
    from cervical_imu_lab.persistence.video_history import load_video_history
    from cervical_imu_lab.services import DemoWorkbenchAdapter
    from cervical_imu_lab.services.jobs import GenerationJobManager
    from cervical_imu_lab.services.models import ExportReceipt
    from cervical_imu_lab.ui.session_video import capture_video

    def bytes_under(root):
        return {path.relative_to(root).as_posix(): path.read_bytes()
                for path in root.rglob("*") if path.is_file()}

    source_video, _edges, _trial = _matched_tracking_tab(qtbot, tmp_path / "video-fixture")
    source_video._tapnext_result_revisions = [source_video.tracking_result]
    tracking = source_video.tracking_result
    graph = _graph(2)
    current, historical = graph["runs"].values()
    historical = replace(historical, run_id="portable-unvisited")
    for run in (current, historical):
        window.ledger.commit(run)
    window.current_result = current
    window.analysis_workspace.register_result(current, select=True)
    # Retired evidence remains opaque portable history, not an active engine.
    key = "a" * 64
    approval = {"report_sha256": key, "reviewed_at": "2026-09-01T00:00:00Z"}
    state = {"selected": key, "approvals": {key: approval}}
    publication = {"schema": 1, "source_mode": "pinned", "aux_ref": key}
    report_artifact = "workspace/validation_reports/report.json"
    report_bytes = b'{"historical":"frozen report"}'
    exported = tmp_path / "frozen-export"
    exported.mkdir()
    (exported / "legacy-artwork.svg").write_bytes(b'<svg xmlns="http://www.w3.org/2000/svg"/>')
    export_bytes = bytes_under(exported)
    window.sessions.record_export(ExportReceipt(current.run_id, exported,
                                                tuple(path for path in exported.iterdir() if path.is_file())))
    assert window.sessions.save()
    sessions = window.sessions
    source_id = sessions.record["session_id"]
    payload, saved_root, saved_record = sessions.store.load_snapshot(source_id)
    payload["domain"]["validation_reports"] = state
    payload["domain"]["consolidated_views"]["publication"] = publication

    def add_real_tracking(destination):
        for path in saved_root.rglob("*"):
            if path.is_file() and path.name not in ("manifest.json", "payload.json"):
                target = destination / path.relative_to(saved_root)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
        payload["video"] = capture_video(source_video, destination)
        target = destination / report_artifact
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(report_bytes)

    sessions.store.save_snapshot(source_id, payload, add_real_tracking,
                                 expected_revision=saved_record["revision"])
    source_video.shutdown()
    payload, source_root, _ = sessions.store.load_snapshot(source_id)
    original_files = bytes_under(source_root)
    original_run = load_session_history(source_root / payload["result_graph"])["runs"]
    original_tracking = load_video_history(source_root / payload["video"]["tracking_bundle"])
    original_catalogue = original_tracking["_history_catalogue"]
    assert original_run.state(historical.run_id) == "unloaded"
    archive = sessions.store.export_session(source_id, tmp_path / "portable.zip")
    imported = sessions.store.import_session(archive, "Portable acceptance")
    imported_id = imported["session_id"]
    imported_payload, imported_root, _ = sessions.store.load_snapshot(imported_id)
    imported_files = bytes_under(imported_root)
    # Import changes session identity/manifest only; scientific and export files
    # retain their exact bytes, including unopened historical artifacts.
    for relative, data in original_files.items():
        if relative != "manifest.json":
            assert (imported_root / relative).read_bytes() == data

    def forbidden(*_args, **_kwargs):
        raise AssertionError("Opening portable evidence must not recompute or rewrite it")

    with monkeypatch.context() as patch:
        patch.setattr(DemoWorkbenchAdapter, "compute", forbidden)
        patch.setattr(GenerationJobManager, "submit", forbidden)
        patch.setattr(sessions.store, "save_snapshot", forbidden)
        assert sessions.open(imported_id)
        from session_hydration_helpers import hydrate_saved_views

        assert window.current_result is None
        hydrate_saved_views(window, qtbot, "processing", "video")
    assert window.current_result.run_id == current.run_id
    assert window._session_run_catalogue.state(historical.run_id) == "unloaded"
    assert not hasattr(window, "stage_k_tab") and not hasattr(window, "stage14_tab")
    retired = window._retired_workspace
    assert retired.domain({})["validation_reports"] == state
    assert retired.views({})["publication"] == publication
    restored_catalogue = window.video_tracking_tab._session_tracking_catalogue
    assert set(restored_catalogue.descriptors) == set(original_catalogue.descriptors)
    for identity, descriptor in restored_catalogue.descriptors.items():
        assert descriptor.to_dict() == original_catalogue.descriptors[identity].to_dict()
        restored = restored_catalogue.resolve(identity)
        np.testing.assert_array_equal(restored.endpoints_xy, tracking.endpoints_xy)
    historical_result = window._session_run_catalogue.resolve(historical.run_id)
    np.testing.assert_array_equal(historical_result.trial_series["E1_1"], historical.trial_series["E1_1"])
    assert bytes_under(exported) == export_bytes
    assert bytes_under(source_root) == original_files
    assert bytes_under(imported_root) == imported_files
    assert (imported_root / report_artifact).read_bytes() == report_bytes
    assert imported_payload["exports"] == payload["exports"]
