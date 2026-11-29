from dataclasses import replace

import pytest
from PySide6.QtWidgets import QMainWindow
from test_run_result_bundle import _result

from cervical_imu_lab.persistence.session_history import load_session_history, save_session_history
from cervical_imu_lab.ui.session_history_ui import history_entries, resolve_entry
from cervical_imu_lab.ui.tabs import RunsTab


@pytest.fixture
def history_window(qapp, tmp_path):
    runs = {f"RUN-{i}": replace(_result(), run_id=f"RUN-{i}") for i in range(3)}
    path = tmp_path / "history.json"
    save_session_history({"runs": runs, "ledger_ids": list(runs)}, path)
    window = QMainWindow()
    window._session_run_catalogue = load_session_history(path)["runs"]
    window._session_history_bindings = {"ledger_ids": list(runs)}
    window._session_restoring = False
    yield window
    window.close()


def test_history_table_lists_unloaded_runs_without_resolution(history_window, monkeypatch):
    window = history_window
    catalogue = window._session_run_catalogue
    monkeypatch.setattr(catalogue, "resolve", lambda *_: pytest.fail("metadata display resolved a RUN"))
    table = RunsTab(window)
    window.setCentralWidget(table)
    table.set_runs(())
    assert table.run_model.rowCount() == 3
    assert table.run_model.data(table.run_model.index(0, 5)) == "2"
    assert "not loaded" in table.provenance.toPlainText()
    assert table.selected_result(resolve=False).run_id == "RUN-2"
    assert all(catalogue.state(key) == "unloaded" for key in catalogue)


def test_explicit_selection_resolves_exact_run_and_restores_guards(history_window):
    catalogue = history_window._session_run_catalogue
    result = resolve_entry(history_window, catalogue.descriptor("RUN-1"))
    assert result.run_id == "RUN-1"
    assert not history_window._session_restoring
    assert catalogue.state("RUN-0") == "unloaded"
    assert catalogue.state("RUN-2") == "unloaded"


def test_failed_exact_selection_does_not_substitute_or_change_history(history_window, monkeypatch):
    catalogue = history_window._session_run_catalogue
    before = tuple(history_entries(history_window))
    def missing(_):
        raise FileNotFoundError("missing RUN-1")
    monkeypatch.setattr(catalogue, "resolve", missing)
    with pytest.raises(FileNotFoundError, match="RUN-1"):
        resolve_entry(history_window, catalogue.descriptor("RUN-1"))
    assert not history_window._session_restoring
    assert tuple(history_entries(history_window)) == before


def test_materialized_entries_override_metadata_without_losing_unvisited_history(history_window):
    catalogue = history_window._session_run_catalogue
    result = catalogue.resolve("RUN-1")
    entries = {value.run_id: value for value in history_entries(history_window, (result,))}
    assert len(entries) == 3
    assert entries["RUN-1"] is result
    assert entries["RUN-0"] is catalogue.descriptor("RUN-0")
