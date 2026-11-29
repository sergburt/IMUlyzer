"""Export journaling must not trigger scientific saves or change historical revisions."""

from hashlib import sha256
from queue import Queue
from threading import Event

import pytest
from test_session_controller import window  # noqa: F401

from cervical_imu_lab.persistence.session_store import SessionConflictError, SessionStore
from cervical_imu_lab.services.generated_figure_artifact import GeneratedFigureArtifact, export_generated


def artifact():
    data = b"already generated, immutable test figure"
    return GeneratedFigureArtifact("example", (("figure.svg", data),),
                                   (("figure.svg", sha256(data).hexdigest()),))


def test_export_journal_is_durable_without_snapshot_changes(tmp_path, monkeypatch):
    store = SessionStore(tmp_path / "library")
    record = store.create_session("Export journal")
    session_id = record["session_id"]
    store.save_snapshot(session_id, {"exports": [], "science": "unchanged"}, expected_revision=0)
    before = store.load_snapshot(session_id)[0]
    # Neither exporting nor writing its journal may verify any scientific snapshot.
    with monkeypatch.context() as patch:
        patch.setattr(SessionStore, "_validate_snapshot",
                      lambda *a: pytest.fail("export revisited a scientific snapshot"))
        receipt = export_generated((artifact(),), tmp_path / "export", Event(), Queue(),
                                   journal=(store.root, session_id))
    assert receipt.journal_saved
    assert not receipt.journal_error
    assert store.get_record(session_id)["revision"] == 1
    assert store.load_snapshot(session_id, 1)[0] == before
    reopened = SessionStore(store.root)
    assert reopened.load_export_receipts(session_id) == [receipt.ledger_entry()]
    assert dict(receipt.file_hashes) == {
        str(path): sha256(path.read_bytes()).hexdigest() for path in receipt.files}
    with pytest.raises(SessionConflictError):
        reopened.save_export_receipt(session_id, receipt.ledger_entry())


def test_generated_export_reopens_once_and_does_not_autosave(window, tmp_path, monkeypatch):  # noqa: F811
    import cervical_imu_lab.ui.session_controller as module

    sessions = window.sessions
    assert sessions.new("Frozen exports", "imu")
    session_id = sessions.record["session_id"]
    revision = sessions.record["revision"]
    receipt = export_generated((artifact(),), tmp_path / "export", Event(), Queue(),
                               journal=(sessions.store.root, session_id))
    assert receipt.journal_saved
    with monkeypatch.context() as patch:
        patch.setattr(module.hashlib, "file_digest", lambda *a: pytest.fail("export rehashed files"))
        patch.setattr(sessions, "result_available", lambda *a: pytest.fail("export triggered a full save"))
        sessions.record_export(receipt)
    assert sessions.exports == [receipt.ledger_entry()]
    assert sessions.record["revision"] == revision
    assert sessions.open(session_id, revision=revision)
    assert sessions.exports == []  # Historical views never acquire newer receipts.
    assert sessions.open(session_id)
    assert sessions.exports == [receipt.ledger_entry()]
    assert sessions.save()
    assert sessions.open(session_id)
    assert len(sessions.exports) == 1  # Journal and saved ledger are de-duplicated.
    assert sessions.exports[0]["receipt_id"] == receipt.receipt_id


def test_failed_receipt_journal_keeps_successful_export(tmp_path, monkeypatch):
    def fail(*_):
        raise OSError("receipt disk unavailable")

    monkeypatch.setattr(SessionStore, "save_export_receipt", fail)
    receipt = export_generated((artifact(),), tmp_path / "export", Event(), Queue(),
                               journal=(tmp_path / "library", "test"))
    assert receipt.directory.is_dir()
    assert not receipt.journal_saved
    assert "receipt disk unavailable" in receipt.journal_error


def test_receipt_journal_failure_does_not_block_scientific_session_open(window, monkeypatch):  # noqa: F811
    from cervical_imu_lab.persistence.session_store import SessionCorruptError

    sessions = window.sessions
    assert sessions.new("Independent receipt journal", "imu")
    session_id = sessions.record["session_id"]

    def corrupt(*_):
        raise SessionCorruptError("unreadable receipt")

    monkeypatch.setattr(sessions.store, "load_export_receipts", corrupt)
    assert sessions.open(session_id)
    assert any("Additional export receipts could not be loaded" in text for text in sessions.warnings)
