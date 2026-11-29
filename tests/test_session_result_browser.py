import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtWidgets import QAbstractItemView
from test_tracking_bundle import tracking_result

from cervical_imu_lab.ui.session_result_browser import SavedResultsDialog, array_inventory


def test_missing_movie_results_are_inspectable_and_read_only(qtbot):
    result = tracking_result()
    graph = {"current": result, "by_backend": {"tapnext": result}}
    tab = SimpleNamespace(_session_detached_tracking=graph, _tracking_result=None)
    window = SimpleNamespace(video_tracking_tab=tab)
    before = result.endpoints_xy.copy()
    dialog = SavedResultsDialog(window)
    qtbot.addWidget(dialog)
    assert "Detached video" in dialog.datasets.item(0).text()
    assert "DETACHED" in dialog.provenance.text()
    index = dialog.array_combo.findData("current.endpoints_xy")
    assert index >= 0
    dialog.array_combo.setCurrentIndex(index)
    assert dialog.table.rowCount() == 2
    assert dialog.table.item(1, 0).text() == "NaN (missing)"
    assert dialog.array_combo.findData("current.valid") >= 0
    assert dialog.array_combo.findData("current.frame_indices") >= 0
    assert dialog.array_combo.findData("current.timestamps_s") >= 0
    assert dialog.table.editTriggers() == QAbstractItemView.EditTrigger.NoEditTriggers
    assert "dtype float64" in dialog.description.text()
    assert tab._tracking_result is None
    assert tab._session_detached_tracking is graph
    np.testing.assert_array_equal(result.endpoints_xy, before)


def test_array_paging_exposes_all_dimensions_without_flattening_or_copying(qtbot):
    array = np.arange(450 * 30).reshape(450, 5, 6)
    tab = SimpleNamespace(_session_detached_tracking={"wide": array})
    dialog = SavedResultsDialog(SimpleNamespace(video_tracking_tab=tab))
    qtbot.addWidget(dialog)
    assert dialog.arrays["wide"] is array
    assert dialog.table.rowCount() == 200
    assert dialog.table.columnCount() == 24
    dialog.row_page.setValue(3)
    dialog.column_page.setValue(2)
    assert dialog.table.rowCount() == 50
    assert dialog.table.columnCount() == 6
    assert dialog.table.item(0, 0).text() == str(array[400, 4, 0])
    assert dialog.table.horizontalHeaderItem(0).text() == "(4, 0)"


def test_inventory_excludes_objects_and_handles_nested_cycles():
    values = {"scalar": np.array(1.5), "unsafe": np.array([object()], dtype=object)}
    values["cycle"] = values
    assert list(array_inventory(values)) == ["scalar"]


def test_empty_browser_and_scalar_arrays_do_not_launch_actions(qtbot):
    empty = SavedResultsDialog(SimpleNamespace())
    qtbot.addWidget(empty)
    assert "No numerical results" in empty.provenance.text()
    scalar = SavedResultsDialog(SimpleNamespace(
        video_tracking_tab=SimpleNamespace(_session_detached_tracking={"scalar": np.array(1.5)})))
    qtbot.addWidget(scalar)
    assert scalar.table.item(0, 0).text() == "1.5"
