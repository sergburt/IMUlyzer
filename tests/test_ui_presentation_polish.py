"""Presentation cleanup must preserve controls, provenance and saved evidence."""
# ruff: noqa: F811 -- shared pytest fixtures

from PySide6.QtWidgets import QGroupBox, QLabel, QSizePolicy
from test_analysis_workspace import source, workspace  # noqa: F401
from test_session_controller import window  # noqa: F401
from test_timing_sensitivity import generated
from test_video_workbench import _synthetic_video

from cervical_imu_lab.services import timing_sensitivity
from cervical_imu_lab.ui.analysis_video_selection import AnalysisVideoSelection
from cervical_imu_lab.ui.parameter_panel import SETUP_GROUP_STYLE


def test_timing_results_default_collapsed_and_toggle_without_recalculation(window, monkeypatch):
    panel = window.methods_workspace.timing_sensitivity
    section = panel.results_section
    assert section.is_collapsed and section.content_widget.isHidden()
    assert section.toggle_button.text() == "Expand"
    assert section.sizePolicy().verticalPolicy() == QSizePolicy.Policy.Maximum
    assert not any(label.text() == timing_sensitivity.LIMITATIONS for label in panel.findChildren(QLabel))
    assert timing_sensitivity.LIMITATIONS in panel.generate_button.toolTip()
    state = {"schema": 1, "results": [generated()], "selected": 0}
    panel.restore_artifact(state)
    assert panel._canvas.hover.isHidden()
    assert panel.layout().indexOf(panel.status) + 1 == panel.layout().indexOf(section)
    assert panel.status.text() == "Saved timing sensitivity restored · no numerical recalculation"
    panel.set_figure_controls_visible(True)
    assert panel._canvas.hover.isHidden()
    panel.select_history(0)
    assert panel._canvas.hover.isHidden()

    def unexpected(*args, **kwargs):
        raise AssertionError("Opening results must not recalculate the study")

    monkeypatch.setattr(timing_sensitivity, "generate", unexpected)
    section.toggle_button.click()
    assert not section.is_collapsed and not section.content_widget.isHidden()
    assert section.toggle_button.text() == "Collapse"
    section.toggle_button.click()
    assert section.is_collapsed and section.toggle_button.text() == "Expand"
    assert panel.capture_artifact() == state


def test_top_bar_action_belongs_to_view(window):
    actions = window.menuBar().actions()
    menus = {action.text(): action.menu() for action in actions}
    assert window.hide_top_bar_action in menus["&View"].actions()
    assert window.hide_top_bar_action not in menus["&Help"].actions()


def test_analysis_cohort_heading_without_explanatory_paragraph(qtbot):
    selector = AnalysisVideoSelection(["E1"])
    qtbot.addWidget(selector)
    labels = selector.findChildren(QLabel)
    heading = next(label for label in labels if label.text() == "Video tracking results")
    assert "saved Processing timing stays fixed" in heading.toolTip()
    assert not any("Default: Processing" in label.text() for label in labels)


def test_analysis_primary_button_row_is_consistent(workspace):
    for view in ("explore", "distributions", "repeatability", "geometry", "supplementary"):
        workspace.open_view(view)
        row = workspace.shared_toolbar.layout().itemAt(0).layout()
        buttons = [row.itemAt(i).widget() for i in range(row.count())]
        assert [w.text() for w in buttons if w in (
            workspace.preview_button, workspace.generate_all_button, workspace.regenerate_all_button,
            workspace.export_all_button, workspace.export_selected_button,
        )] == ["Generate selected", "Generate all", "Re-generate all", "Export all",
               "Export selected figure…"]
        selector = workspace.supplementary.figure_combo if view == "supplementary" else workspace.figure_combo
        visible_controls = [w for w in buttons if w is not None and not w.isHidden()]
        assert visible_controls.index(workspace.paired_connections) == visible_controls.index(selector) + 1
        assert not workspace.paired_connections.isHidden()
        assert workspace.interactive_preview_button in buttons
        assert workspace.use_view_button in buttons
        assert not workspace.interactive_preview_button.isHidden()
        assert not workspace.use_view_button.isHidden()


def test_supplementary_saved_preview_has_no_permanent_captions(workspace, monkeypatch):
    from threading import Event

    from cervical_imu_lab.services import analysis_supplementary as service

    panel = workspace.supplementary
    artifact = service.prepare("S4", generated(), "median_absolute", Event())
    monkeypatch.setattr(panel, "styled_artifact", lambda _: artifact)
    panel.figure_combo.setCurrentIndex(panel.figure_combo.findData("S4"))
    panel.show_saved()
    assert panel._preview is not None
    assert panel.source_label.isHidden() and panel.provenance.isHidden() and panel.status.isHidden()
    assert "Saved S4" in panel.figure_combo.toolTip()
    monkeypatch.setattr(panel, "styled_artifact", lambda _: None)
    panel.show_saved()
    assert not panel.status.isHidden()
    assert "not generated" in panel.status.text()


def test_video_setup_titles_spacing_tracking_heading_and_hidden_hash(window, tmp_path):
    tab = window.video_tracking_tab
    expected = {"Video preparation", "Holder geometry", "Holders edges mapping", "Tracking input",
                "Tracking backend", "A/B Comparison", "Session"}
    groups = {group.title(): group for group in tab.findChildren(QGroupBox)}
    assert expected <= groups.keys()
    for title in expected:
        group = groups[title]
        assert group.styleSheet() == SETUP_GROUP_STYLE
        margins = group.layout().contentsMargins()
        assert (margins.left(), margins.top(), margins.right(), margins.bottom()) == (10, 4, 10, 10)
    assert tab.analysis_section.title_label.full_title == "Tracking Analysis"
    assert tab.shared_plots.message.isHidden()
    quality = tab.shared_plots.plots[3]
    assert quality.source_note.isHidden() and quality.key.isHidden()
    tab.shared_plots.set_measurements(None, [])
    assert quality.source_note.isHidden() and quality.key.isHidden()
    assert "Visibility/confidence source" in quality.visibility.toolTip()
    assert "Teal = valid observation" in quality.visibility.toolTip()
    tab.shared_plots.set_navigation_note("Frozen scientific comparison")
    assert tab.shared_plots.message.isHidden()
    assert "Frozen scientific comparison" in tab.shared_plots.tabs.toolTip()
    video = tmp_path / "synthetic.mp4"
    _synthetic_video(video)
    assert tab.open_video(video)
    assert "SHA-256" not in tab.video_metadata_label.text()
    assert tab._video_sha256 in tab.video_metadata_label.toolTip()

