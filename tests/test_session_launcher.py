from cervical_imu_lab import __main__ as entrypoint
from cervical_imu_lab import core_adapter
from cervical_imu_lab.ui import session_recovery_window


def test_missing_corpus_opens_read_only_saved_session_recovery(monkeypatch, tmp_path):
    calls = []
    def missing(*args, **kwargs):
        raise FileNotFoundError("original workbook unavailable")
    monkeypatch.setattr(core_adapter, "CorpusWorkbenchAdapter", missing)
    monkeypatch.setattr(session_recovery_window, "run_session_recovery",
                        lambda root, error: calls.append((root, error)) or 7)
    assert entrypoint.main(["--repo-root", str(tmp_path)]) == 7
    assert calls == [(tmp_path.resolve(), "original workbook unavailable")]


def test_headless_smoke_failure_does_not_start_interactive_recovery(monkeypatch, tmp_path):
    def missing(*args, **kwargs):
        raise FileNotFoundError("original workbook unavailable")
    def forbidden(*args, **kwargs):
        raise AssertionError("headless validation must not open a recovery window")
    monkeypatch.setattr(core_adapter, "CorpusWorkbenchAdapter", missing)
    monkeypatch.setattr(session_recovery_window, "run_session_recovery", forbidden)
    assert entrypoint.main(["--repo-root", str(tmp_path), "--smoke-test"]) == 2
