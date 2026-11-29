"""Stable figure labels and layout hydration on first display, without model jobs."""

import pytest
from PySide6.QtCore import QSignalBlocker, Qt
from test_analysis_workspace import source as source_fixture
from test_analysis_workspace import workspace as workspace_fixture

from cervical_imu_lab.services.analysis_figure_labels import ANALYSIS_FIGURE_NUMBERS
from cervical_imu_lab.services.analysis_grid_blocks import GRID_BLOCKS
from cervical_imu_lab.ui.analysis_workspace import FIGURE_HOMES
from cervical_imu_lab.services.scientific_figures import ScientificFigureService


@pytest.fixture
def source():
    return source_fixture.__wrapped__()


@pytest.fixture
def workspace(qtbot, source):
    return workspace_fixture.__wrapped__(qtbot, source)


def test_analysis_and_shared_renderer_have_stable_numbers(workspace, qtbot):
    assert set(ANALYSIS_FIGURE_NUMBERS) == {key for ids in FIGURE_HOMES.values() for key in ids}
    assert [number for fid, number in ANALYSIS_FIGURE_NUMBERS.items() if fid not in GRID_BLOCKS] == [
        f"A{i}" for i in range(1, 38)
    ]
    catalogue = {item.figure_id for item in ScientificFigureService().catalogue()}
    for home in FIGURE_HOMES:
        workspace.open_view(home)
        for row in range(workspace.figure_combo.count()):
            identity = workspace.figure_combo.itemData(row)
            title = workspace.figure_combo.itemText(row)
            number = ANALYSIS_FIGURE_NUMBERS[identity].replace("-", ".")
            assert title.startswith(number + " · ")
            assert identity in catalogue
    for row in range(workspace.figure_selector.count()):
        item = workspace.figure_selector.item(row)
        identity = item.data(Qt.ItemDataRole.UserRole)
        number = ANALYSIS_FIGURE_NUMBERS[identity].replace("-", ".")
        assert item.text().startswith(number + " · ")


@pytest.mark.parametrize("home", FIGURE_HOMES)
def test_signal_blocked_startup_attaches_panel_without_tab_roundtrip(workspace, qtbot, home):
    with QSignalBlocker(workspace.views):
        workspace.open_view(home)
    workspace.scientific_panel.hide()  # Simulate an earlier hidden-parent startup projection.
    workspace.show()
    qtbot.waitUntil(workspace.scientific_panel.isVisible)
    assert workspace.scientific_panel.parentWidget() is workspace._pages[home]
    assert workspace.selected_figure_id in FIGURE_HOMES[home]
    assert workspace.figure_host_layout.count() == 1  # Explicit empty state, not a blank panel.
    assert workspace.result is None
    assert workspace._canvas is None


def test_saved_exact_preview_waits_for_explicit_preview_on_first_show(workspace, source, qtbot, monkeypatch):
    workspace.register_result(source, select=True)
    workspace.refresh_scientific_preview()
    assert workspace._canvas is not None
    state = workspace.capture_state()
    before = workspace._preview_binding.copy()
    workspace.restore_state(state, {source.run_id: source})
    assert workspace._canvas is None
    monkeypatch.setattr(
        workspace.service, "render", lambda *_args, **_kwargs: pytest.fail("Tab open rendered")
    )
    workspace.show()
    qtbot.wait(100)
    assert workspace._canvas is None
    assert workspace._preview_future is None
    assert workspace._preview_binding == before
    assert workspace.scientific_panel.isVisible()
