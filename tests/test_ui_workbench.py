from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QCheckBox, QLabel, QSizePolicy

from cervical_imu_lab.core_adapter import CorpusWorkbenchAdapter
from cervical_imu_lab.services import DemoWorkbenchAdapter, RunMode
from cervical_imu_lab.ui import ParameterPanel, WorkbenchWindow, plotting_capabilities


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    app = QApplication.instance() or QApplication([])
    yield app


def _wait_until(qapp: QApplication, predicate, timeout_ms: int = 5000) -> None:
    deadline = time.monotonic() + timeout_ms / 1000.0
    while time.monotonic() < deadline:
        qapp.processEvents()
        if predicate():
            return
        QTest.qWait(10)
    raise AssertionError("condition was not reached before timeout")


def test_none_adapter_is_a_visible_blocker(qapp: QApplication, tmp_path: Path) -> None:
    window = WorkbenchWindow(adapter=None, repo_root=tmp_path)
    assert not window.is_initialized
    assert "Initialization blocked" in window.statusBar().currentMessage()
    assert window.centralWidget() is not None
    window.close()


def test_real_parameter_panel_exposes_reverse_sensor_assignment(qapp: QApplication) -> None:
    app_root = Path(__file__).resolve().parents[1]
    adapter = CorpusWorkbenchAdapter(app_root.parent, app_root=app_root)
    panel = ParameterPanel(adapter.parameter_specs())
    matching = [
        widget
        for widget in panel.findChildren(QCheckBox)
        if widget.accessibleName() == "Reverse recorded sensor order"
    ]
    assert len(matching) == 1
    assert matching[0].isChecked() is False
    matching[0].setChecked(True)
    assert panel.values()["reverse_sensor_assignment"] is True
    panel.close()
    qapp.processEvents()


def test_workbench_tabs_registry_preview_commit_and_frame_labels(
    qapp: QApplication, tmp_path: Path, monkeypatch
) -> None:
    window = WorkbenchWindow(adapter=DemoWorkbenchAdapter(), repo_root=tmp_path)
    window.show()
    assert window.is_initialized
    assert window.tabs.count() == len(WorkbenchWindow.TAB_TITLES)
    assert tuple(window.tabs.tabText(index) for index in range(window.tabs.count())) == (
        WorkbenchWindow.TAB_TITLES
    )
    assert plotting_capabilities()["pyqtgraph"] or plotting_capabilities()["matplotlib"]
    values = window.algorithm_tab.parameter_values()
    assert "spatial_smoothness" in values
    assert "mean_link_length_mm" in values
    window.algorithm_tab.auto_preview.setChecked(False)
    # Demo has no raw input accessor: a reviewed calibration override must not
    # be fabricated from its generated output. Raw/core boundary tests are separate.
    assert not window.calibration_tab.find_candidates_button.isEnabled()

    displayed = []
    window.resultDisplayed.connect(displayed.append)
    preview_generation = window.start_run(RunMode.PREVIEW)
    assert preview_generation is not None
    _wait_until(qapp, lambda: len(displayed) >= 1)
    preview = displayed[-1]
    assert preview.mode is RunMode.PREVIEW
    assert preview.context["calibration"]["request"] == "not_requested"
    assert "S8/C7 body-relative physiological sagittal" in preview.frame
    assert window.algorithm_tab.mode_badge.text() == "PREVIEW"
    assert not hasattr(window.algorithm_tab, "frame_badge")
    assert window.clock.maximum == pytest.approx(preview.time_s[-1])
    assert "branch:causal_vqf:robust" in window.algorithm_tab.trajectories.checked_data()
    assert "branch:causal_vqf:discrete" in window.algorithm_tab.trajectories.checked_data()
    # The demo has no retained discrete reconstruction: do not substitute robust data for B.
    assert "Discrete baseline — not available" in window.algorithm_tab.trial_availability.text()
    assert not hasattr(window.algorithm_tab, "phase_label")
    assert window.analysis_workspace.result is None  # completion never changes its source
    window.analysis_workspace.register_result(preview, select=True)
    assert window.overlay_tab.endpoint_boxplots.observation_count == 22
    assert "13 flexion, 9 extension" in window.overlay_tab.endpoint_boxplot_note.text()
    assert window.overlay_tab.sensor_displacement_boxplots.observation_count == 22 * 8
    assert window.overlay_tab.sensor_displacement_boxplots.trial_count == 22
    assert "13 flexion trials" in window.overlay_tab.sensor_displacement_boxplot_note.text()
    assert "9 extension trials" in window.overlay_tab.sensor_displacement_boxplot_note.text()
    view_range = window.algorithm_tab.chain_plot.chain_view_range
    assert view_range is not None
    if window.algorithm_tab.chain_plot.backend_name == "pyqtgraph":
        rendered_range = np.asarray(window.algorithm_tab.chain_plot._plot.viewRange())
    else:
        rendered_range = np.asarray(
            [
                window.algorithm_tab.chain_plot._axes.get_xlim(),
                window.algorithm_tab.chain_plot._axes.get_ylim(),
            ]
        )
    current_points, _description = window.algorithm_tab._selected_chain("branch:causal_vqf:robust", 0.5)
    assert current_points is not None
    np.testing.assert_array_equal(current_points[0], 0.0)
    window.clock.seek(float(preview.time_s[-1]))
    qapp.processEvents()
    assert window.algorithm_tab.chain_plot.chain_view_range == view_range
    if window.algorithm_tab.chain_plot.backend_name == "pyqtgraph":
        rendered_range_after = np.asarray(window.algorithm_tab.chain_plot._plot.viewRange())
    else:
        rendered_range_after = np.asarray(
            [
                window.algorithm_tab.chain_plot._axes.get_xlim(),
                window.algorithm_tab.chain_plot._axes.get_ylim(),
            ]
        )
    np.testing.assert_allclose(rendered_range_after, rendered_range)

    committed = []
    window.runCommitted.connect(committed.append)
    commit_generation = window.start_run(RunMode.COMMITTED)
    assert commit_generation == preview_generation + 1
    _wait_until(qapp, lambda: bool(committed), timeout_ms=7000)
    assert len(window.ledger) == 1
    assert window.runs_tab.run_model.rowCount() == 1
    assert committed[-1].mode is RunMode.COMMITTED
    assert window.algorithm_tab.mode_badge.text() == "COMMITTED RUN"
    assert window.algorithm_tab.trajectories.findData(committed[-1].run_id) == -1
    # A trial absent from the retained trajectories must not leave the old curve visible,
    # even with Live preview checked. Browsing calculated evidence does not schedule a RUN.
    window._preview_timer.stop()
    window.algorithm_tab.auto_preview.setChecked(True)
    previous = window.algorithm_tab.result
    window.algorithm_tab.set_active_trial("E1_2")
    qapp.processEvents()
    assert window.algorithm_tab.result is previous
    assert window.algorithm_tab.mode_badge.text() == "NOT AVAILABLE"
    assert not window._preview_timer.isActive()
    window.algorithm_tab.set_active_trial("E1_1")
    assert window.algorithm_tab._selected_chain_sequence("branch:causal_vqf:robust")[0] is not None
    monkeypatch.setattr(window.sessions, "can_close", lambda: True)
    window.close()
    qapp.processEvents()


def test_video_proxy_is_explicit_context_only(qapp: QApplication, tmp_path: Path) -> None:
    video_dir = tmp_path / "measurments" / "video"
    proxy_dir = tmp_path / "outputs" / "final_article_2026-08-15" / "handoff" / "video_audit"
    video_dir.mkdir(parents=True)
    proxy_dir.mkdir(parents=True)
    (video_dir / "E2.mp4").write_bytes(b"")
    (proxy_dir / "V2_pose_landmarks.csv").write_text(
        "pts_s,head_to_shoulder_deg\n0.0,2.0\n0.5,3.5\n",
        encoding="utf-8",
    )
    window = WorkbenchWindow(adapter=DemoWorkbenchAdapter(), repo_root=tmp_path)
    context_text = " ".join(
        label.text()
        for label in window.algorithm_tab.video.findChildren(type(window.algorithm_tab.video.source))
    )
    assert "2D proxy / context only" not in context_text
    assert "NOT HARDWARE SYNCHRONIZED" not in context_text
    context = window.algorithm_tab.video.run_context()
    assert context["evidence_level"] == "context"
    assert context["synchronization"] == "manual_offset_not_hardware_synchronized"
    window.algorithm_tab.video.set_series("E2")
    assert window.algorithm_tab.video._video_path.name == "E2.mp4"
    assert window.algorithm_tab.video._proxy_time.size == 2
    window.close()


def test_video_surface_exposes_a_draggable_resize_splitter(
    qapp: QApplication, tmp_path: Path
) -> None:
    window = WorkbenchWindow(adapter=DemoWorkbenchAdapter(), repo_root=tmp_path)
    window.show()
    window.tabs.setCurrentWidget(window.algorithm_tab)
    qapp.processEvents()

    internal_splitter = window.algorithm_tab.video.video_detail_splitter
    assert internal_splitter.orientation() is Qt.Orientation.Vertical
    assert internal_splitter.childrenCollapsible() is False
    assert "enlarge the video" in internal_splitter.handle(1).toolTip().lower()
    assert window.algorithm_tab.video.video_details_scroll.widgetResizable()

    total_height = sum(internal_splitter.sizes())
    internal_splitter.setSizes([max(1, total_height - 90), 90])
    qapp.processEvents()
    resized = internal_splitter.sizes()
    assert resized[0] > resized[1]
    assert window.algorithm_tab.video.video_details_scroll.verticalScrollBar().maximum() > 0

    video_surface = window.algorithm_tab.video._video_widget
    if video_surface is not None:
        assert video_surface.maximumHeight() == 16_777_215
        assert video_surface.sizePolicy().verticalPolicy() is QSizePolicy.Policy.Expanding

    window.close()
    qapp.processEvents()


def test_processing_panels_stay_expanded_and_keep_resizable_splitters(
    qapp: QApplication, tmp_path: Path
) -> None:
    window = WorkbenchWindow(adapter=DemoWorkbenchAdapter(), repo_root=tmp_path)
    window.show()
    window.tabs.setCurrentWidget(window.algorithm_tab)
    qapp.processEvents()

    assert not hasattr(window.algorithm_tab, "diagnostics_section")
    assert window.algorithm_tab.parameter_panel.isAncestorOf(window.algorithm_tab.trajectories)

    for panel in (window.algorithm_tab.video, window.algorithm_tab.signal_section,
                  window.algorithm_tab.chain_section):
        assert panel.toggle_button.isHidden()
        panel.set_collapsed(True)  # Old saved collapsed state cannot hide these panels.
        assert not panel.is_collapsed
        assert not panel.content_widget.isHidden()
    splitter = window.algorithm_tab.center_splitter
    # The offscreen screen can clamp both children to their minimum heights
    # after startup sizing. A draggable-ratio test needs space above those minima.
    splitter.setMinimumHeight(splitter.minimumSizeHint().height() + 250)
    qapp.processEvents()
    splitter.setSizes([500, 250])
    qapp.processEvents()
    assert splitter.sizes()[0] > splitter.sizes()[1]

    window.close()
    qapp.processEvents()


def test_header_omits_research_workbench_notice(qapp: QApplication, tmp_path: Path) -> None:
    window = WorkbenchWindow(adapter=DemoWorkbenchAdapter(), repo_root=tmp_path)
    header_text = " ".join(label.text() for label in window.findChildren(QLabel))
    assert "RESEARCH WORKBENCH · NOT CLINICAL" not in header_text
    assert "CORE ADAPTER" not in header_text
    assert "Local scientific workbench" not in header_text
    assert window.windowTitle() == "IMUlyzer"
    assert window.findChild(QLabel, "appTitle").text() == "IMUlyzer"
    assert window.findChild(QLabel, "appSubtitle") is None
    assert [action.text() for action in window.menuBar().actions()] == ["&File", "&View", "&Help"]
    window.close()
    qapp.processEvents()


def test_help_menu_hides_and_restores_top_bar(qapp: QApplication, tmp_path: Path) -> None:
    window = WorkbenchWindow(adapter=DemoWorkbenchAdapter(), repo_root=tmp_path)
    window.show()
    qapp.processEvents()

    action = window.hide_top_bar_action
    header = window._top_header
    assert header is not None
    assert action.text() == "Hide top bar"
    assert action.isCheckable()
    assert action.isEnabled()
    assert action.isChecked() is False
    assert header.isHidden() is False

    action.trigger()
    qapp.processEvents()
    assert action.isChecked() is True
    assert header.isHidden() is True

    action.trigger()
    qapp.processEvents()
    assert action.isChecked() is False
    assert header.isHidden() is False

    window.close()
    qapp.processEvents()


def test_removed_workspaces_are_not_constructed_or_exposed(qapp, tmp_path):
    window = WorkbenchWindow(adapter=DemoWorkbenchAdapter(), repo_root=tmp_path,
                             session_root=tmp_path / "library", restore_session=False)
    try:
        assert tuple(window.tabs.tabText(i) for i in range(window.tabs.count())) == (
            "Sessions", "Data", "Processing", "Video", "3D", "Methods", "Analysis")
        assert not any(hasattr(window, attr) for attr in
                       ("stage_k_tab", "stage14_tab", "publications2_workspace"))
        assert not {"validation", "publication", "publications2"} & window._workspace_widgets.keys()
        assert "stage_k" not in window.sessions.workflow["steps"]
        assert "stage14" not in window.sessions.workflow["steps"]
        assert not hasattr(window.video_tracking_tab, "stageKTrackingReady")
        assert window.video_tracking_tab.analysis_tabs.tabText(
            window.video_tracking_tab.analysis_tabs.indexOf(window.video_tracking_tab.validation_page)
        ) == "Stage E validation"
    finally:
        window.close()
        qapp.processEvents()
