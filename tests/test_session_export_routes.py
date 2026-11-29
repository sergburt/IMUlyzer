"""Every active workspace export is retained by its owning session."""

from hashlib import sha256
from queue import Queue
from threading import Event
from types import SimpleNamespace

import pytest
from test_workspace_transaction import window  # noqa: F401

from cervical_imu_lab.services.generated_figure_artifact import GeneratedFigureArtifact, export_generated
from cervical_imu_lab.services.scientific_figures import FigureExportReceipt, PublicationExportMode


@pytest.mark.parametrize("workspace", ["analysis_workspace", "methods_workspace", "model3d_workspace"])
def test_workspace_export_signal_persists_exact_files_and_receipt(window, tmp_path, monkeypatch, workspace):  # noqa: F811
    sessions = window.sessions
    session_id = sessions.record["session_id"]
    content = b"frozen selected figure and exact-source provenance"
    if workspace == "analysis_workspace":
        artifact = GeneratedFigureArtifact("example", (("figure.svg", content),),
                                           (("figure.svg", sha256(content).hexdigest()),))
        receipt = export_generated((artifact,), tmp_path / "export", Event(), Queue())
    else:
        source = tmp_path / "source.svg"
        source.write_bytes(content)
        if workspace == "methods_workspace":
            receipt = FigureExportReceipt("a" * 64, PublicationExportMode.DIAGNOSTIC, tmp_path, (source,))
        else:
            receipt = SimpleNamespace(directory=tmp_path, files=(source,), figure_id="3D-TIMELINE",
                                      source_sha256="b" * 64)
    # Keep this test deterministic: exercise the real handler, then explicitly
    # save instead of running its queued autosave during Qt event processing.
    monkeypatch.setattr(sessions, "result_available", lambda *_: sessions.changed())
    getattr(window, workspace).exportCompleted.emit(receipt)
    assert sessions.dirty and len(sessions.exports) == 1
    expected = {sha256(path.read_bytes()).hexdigest() for path in receipt.files}
    assert set(sessions.exports[0]["file_hashes"].values()) == expected
    assert sessions.save()
    assert sessions.open(session_id)
    assert len(sessions.exports) == 1
    payload, root, _ = sessions.store.load_snapshot(session_id)
    entry = payload["exports"][0]
    assert set(entry["file_hashes"].values()) == expected
    assert {sha256((root / name).read_bytes()).hexdigest() for name in entry["files"]} == expected
