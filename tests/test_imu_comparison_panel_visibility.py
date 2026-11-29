"""Alternative results pages preserve arrays and give plots the expanding pane."""

import pytest
from test_imu_comparison_figures import _grid_dataset

from cervical_imu_lab.services.models import TrialRecord
from cervical_imu_lab.ui.imu_comparison_workspace import ImuComparisonWorkspace


@pytest.fixture
def workspace(qtbot):
    tab = ImuComparisonWorkspace(adapter=object(), trials=(TrialRecord("E1_1", "E1", "E-to-F", 1.0, 100.0),))
    qtbot.addWidget(tab)
    tab.resize(1280, 800)
    tab.show()
    result = _grid_dataset().result
    tab._manifest = result.manifest
    tab._result = result
    tab._populate_result()
    tab._populate_figure_comparators()
    tab.figure_combo.setCurrentIndex(tab.figure_combo.findData("IMU-C3"))
    tab.render_button.click()
    qtbot.waitUntil(
        lambda: tab.figure_host_layout.itemAt(0).widget().objectName() == "imuComparisonFigureCanvas"
    )
    yield tab
    tab.shutdown()


def test_results_pages_replace_stacked_panels_without_losing_records(workspace):
    tab = workspace
    canvas = tab.figure_host_layout.itemAt(0).widget()
    result = tab._result
    selected = tab._selected_figure_comparators()
    rows = tab.attempt_table.rowCount()
    assert [tab.result_views.tabText(index) for index in range(3)] == ["Plots", "Metrics", "Run details"]
    assert tab.figure_card.isVisible()
    assert not tab.attempt_table.isVisible()
    assert not tab.toggle_attempts_button.isVisible()
    assert not hasattr(tab, "toggle_source_button")
    tab.result_views.setCurrentIndex(2)
    assert tab.attempt_table.isVisible()
    assert not hasattr(tab, "source_card")
    assert not canvas.isVisible()
    assert tab.result_summary.isVisible()
    tab.result_views.setCurrentIndex(0)
    assert tab.figure_host_layout.itemAt(0).widget() is canvas
    assert tab._result is result
    assert tab.attempt_table.rowCount() == rows
    assert tab._selected_figure_comparators() == selected


def test_legacy_collapse_hook_preserves_setup_width_and_existing_canvas(workspace, qtbot):
    tab = workspace
    tab.comparison_splitter.setSizes((370, 850))
    qtbot.wait(20)
    width = tab.comparison_splitter.sizes()[0]
    canvas = tab.figure_host_layout.itemAt(0).widget()
    original_width = canvas.width()
    tab.toggle_setup_button.click()
    qtbot.waitUntil(lambda: canvas.width() > original_width)
    assert tab.comparison_splitter.sizes()[0] == 0
    assert not tab.toggle_setup_button.isVisible()  # Legacy header is no longer exposed.
    tab.toggle_setup_button.click()
    qtbot.waitUntil(lambda: tab.comparison_splitter.sizes()[0] > 0)
    assert abs(tab.comparison_splitter.sizes()[0] - width) <= 2
    assert tab.figure_host_layout.itemAt(0).widget() is canvas


def test_metrics_are_existing_figure_tables_and_not_new_estimands(workspace):
    tab = workspace
    tab.result_views.setCurrentIndex(1)
    assert tab._metric_tables
    source = tab._metric_tables[0]
    assert tab.metrics_table.rowCount() == len(source.rows)
    assert tab.metrics_table.columnCount() == len(source.columns)
    for row, values in enumerate(source.rows):
        for column, value in enumerate(values):
            assert tab.metrics_table.item(row, column).text() == (
                "Unavailable" if value is None else str(value)
            )
    assert tab._result.manifest.run_id in tab.metrics_identity.text()


def test_executed_result_and_figure_selection_survive_results_page_changes(workspace):
    tab = workspace
    result = tab._result
    figure = tab.figure_combo.currentData()
    comparators = tab._selected_figure_comparators()
    tab.result_views.setCurrentIndex(2)
    tab.result_views.setCurrentIndex(0)
    assert tab._result is result
    assert tab.figure_combo.currentData() == figure
    assert tab._selected_figure_comparators() == comparators
    assert not hasattr(tab, "source_combo")


def test_compact_viewport_scrolls_instead_of_crushing_plot_labels(workspace, qtbot):
    tab = workspace
    tab.resize(1280, 480)
    qtbot.waitUntil(lambda: tab.figure_scroll.verticalScrollBar().maximum() > 0)
    canvas = tab.figure_host_layout.itemAt(0).widget()
    assert canvas.height() >= 340
    assert tab.figure_scroll.viewport().height() < canvas.height()
    tab.figure_scroll.verticalScrollBar().setValue(tab.figure_scroll.verticalScrollBar().maximum())
    assert tab.figure_host_layout.itemAt(0).widget() is canvas
