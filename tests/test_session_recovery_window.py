from pathlib import Path

import numpy as np
import pytest

from cervical_imu_lab.persistence.session_store import SessionStore
from cervical_imu_lab.persistence.tracking_bundle import save_tracking_bundle
from cervical_imu_lab.services.models import EvidenceTier, RunMode, RunResult
from cervical_imu_lab.ui.session_bindings import SCHEMA
from cervical_imu_lab.ui.session_recovery_window import SessionRecoveryWindow
from cervical_imu_lab.ui.session_video import SCHEMA as VIDEO_SCHEMA


@pytest.fixture
def saved_library(tmp_path):
    store = SessionStore(tmp_path / "library")
    record = store.create_session("Recovery experiment")
    result = RunResult(
        generation_id=1,
        run_id="saved-measured-result",
        mode=RunMode.PREVIEW,
        evidence_tier=EvidenceTier.EXPLORATORY,
        algorithm_name="saved algorithm",
        algorithm_version="1",
        frame="S8-relative",
        position_unit="mm",
        angle_unit="deg",
        time_s=np.array([0.0, 1.0]),
        positions=np.arange(12, dtype=float).reshape(2, 2, 3),
        orientations_deg=np.zeros((2, 2)),
        signal_series={},
        trial_series={},
        metrics={},
        diagnostics={},
        parameters={"input_window": 512},
    )
    graph = {
        "runs": {result.run_id: result},
        "ledger_ids": [],
        "current_id": result.run_id,
        "comparison_source_ids": [],
        "publication_sources": [],
        "geometry": None,
    }

    def artifacts(directory):
        save_tracking_bundle(graph, directory / "results.zip")

    payload = {
        "schema": SCHEMA,
        "schema_version": 1,
        "settings": {"algorithm": {"window": 512}},
        "domain": {"trial_sources": {"trial": {"path": "missing.csv"}}},
        "result_graph": "results.zip",
        "comparisons": [],
        "video": {"schema": VIDEO_SCHEMA},
        "workflow": {"steps": {"algorithm": {"required": True, "status": "complete"}}},
    }
    store.save_snapshot(record["session_id"], payload, artifacts)
    return store, record["session_id"], result


def _bytes_under(root):
    return {
        str(path.relative_to(root)): path.read_bytes() for path in Path(root).rglob("*") if path.is_file()
    }


def test_recovery_opens_last_saved_without_adapter_or_mutation(qtbot, saved_library, tmp_path):
    store, identity, original = saved_library
    before = _bytes_under(store.root)
    window = SessionRecoveryWindow(tmp_path, "Workbook is missing", session_root=store.root)
    qtbot.addWidget(window)
    assert window.record["session_id"] == identity
    assert window.current_result.mode is RunMode.PREVIEW
    np.testing.assert_array_equal(window.current_result.positions, original.positions)
    assert not hasattr(window, "adapter") and not hasattr(window, "jobs")
    assert "UNVERIFIED" in window.page.progress_bar.format()
    assert window.page.steps_table.item(0, 1).text() == "Unverified"
    assert not window.page.save_button.isEnabled()
    for key in ("rename", "archive", "trash", "restore", "duplicate", "template", "locate"):
        assert not window.page._selection_buttons[key].isEnabled()
    assert window.settings_view.isReadOnly()
    assert "512" in window.settings_view.toPlainText()
    dialog = window.browse_results()
    assert dialog.datasets.count() >= 1
    assert any("positions" in name for name in dialog.arrays)
    dialog.close()
    window.close()
    assert _bytes_under(store.root) == before


def test_recovery_history_and_export_leave_snapshot_and_pointer_unchanged(qtbot, saved_library, tmp_path):
    store, identity, _ = saved_library
    payload, directory, _ = store.load_snapshot(identity)
    graph_bytes = (directory / "results.zip").read_bytes()
    payload["settings"]["algorithm"]["window"] = 256
    store.save_snapshot(identity, payload, lambda target: (target / "results.zip").write_bytes(graph_bytes))
    before = _bytes_under(store.root)
    window = SessionRecoveryWindow(tmp_path, "Source unavailable", session_root=store.root)
    qtbot.addWidget(window)
    window.show_history(identity)
    assert window.page.history_combo.count() == 2
    window.open_session(identity, revision=1)
    assert window.record["revision"] == 1
    assert store.get_record(identity)["revision"] == 2
    exported = window.export_session(identity, tmp_path / "export.zip")
    assert exported.is_file()
    window.close()
    assert _bytes_under(store.root) == before


def test_recovery_corrupt_new_snapshot_does_not_clear_current_results(qtbot, saved_library, tmp_path):
    store, identity, _ = saved_library
    window = SessionRecoveryWindow(tmp_path, "Missing inputs", session_root=store.root)
    qtbot.addWidget(window)
    current = window.current_result
    corrupt = store.create_session("Corrupted snapshot")
    store.save_snapshot(corrupt["session_id"], {"schema": "unsupported"})
    assert window.guarded(window.open_session, corrupt["session_id"]) is False
    assert window.current_result is current
    assert window.record["session_id"] == identity
    assert "Stored files were not changed" in window.page.warning_label.text()


def test_empty_library_recovery_is_explicitly_read_only(qtbot, tmp_path):
    window = SessionRecoveryWindow(tmp_path, "No measurement adapter", session_root=tmp_path / "empty")
    qtbot.addWidget(window)
    assert window.record is None and window.current_result is None
    assert not window.browse_button.isEnabled()
    assert not window.page.new_button.isEnabled()
