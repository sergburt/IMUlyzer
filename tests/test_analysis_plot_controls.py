"""Analysis plot controls are opt-in presentation, never a scientific change."""
# ruff: noqa: F811 -- shared pytest fixtures

from test_analysis_workspace import source, workspace  # noqa: F401
from test_session_controller import window  # noqa: F401


def test_controls_hidden_and_toggle_preserves_figure(workspace, source, monkeypatch):
    workspace.register_result(source, select=True)
    assert workspace.refresh_scientific_preview()
    widget = next(iter(workspace._recent_previews.values()))
    canvas = workspace._canvas
    specification = workspace._preview_figure_spec
    assert widget.toolbar.isHidden()
    assert widget.curves.isHidden()

    def unexpected(*args, **kwargs):
        raise AssertionError("Showing controls must not regenerate scientific data")

    monkeypatch.setattr(workspace.service, "render", unexpected)
    workspace.set_figure_controls_visible(True)
    assert not widget.toolbar.isHidden()
    assert not widget.curves.isHidden()
    workspace.set_figure_controls_visible(False)
    assert widget.toolbar.isHidden()
    assert widget.curves.isHidden()
    assert workspace._canvas is canvas
    assert workspace._preview_figure_spec is specification


def test_new_preview_keeps_control_visibility_choice(workspace, source):
    workspace.set_figure_controls_visible(True)
    workspace.register_result(source, select=True)
    assert workspace.refresh_scientific_preview()
    assert all(not w.toolbar.isHidden() for w in workspace._recent_previews.values())
    workspace.set_figure_controls_visible(False)
    assert workspace.refresh_scientific_preview()
    assert all(w.toolbar.isHidden() for w in workspace._recent_previews.values())


def test_view_menu_controls_analysis_and_methods(window):
    action = window.analysis_figure_controls_action
    menu_actions = window.menuBar().actions()
    view_action = next(a for a in menu_actions if a.text() == "&View")
    menu = view_action.menu()
    assert action in menu.actions()
    assert action.isCheckable() and action.isEnabled() and not action.isChecked()
    assert action.text() == "Analysis and Methods plot controls"
    assert not window.analysis_workspace._figure_controls_visible
    assert not window.methods_workspace.timing_sensitivity._figure_controls_visible
    action.trigger()
    assert window.analysis_workspace._figure_controls_visible
    assert window.methods_workspace.timing_sensitivity._figure_controls_visible
    action.trigger()
    assert not window.analysis_workspace._figure_controls_visible
    assert not window.methods_workspace.timing_sensitivity._figure_controls_visible


def test_timing_controls_follow_toggle_and_history_without_recomputation(window, monkeypatch):
    from test_timing_sensitivity import generated

    from cervical_imu_lab.services import timing_sensitivity as service

    panel = window.methods_workspace.timing_sensitivity
    state = {"schema": 1, "results": [generated()], "selected": 0}
    panel.restore_artifact(state)
    canvas = panel._canvas
    assert canvas.toolbar.isHidden() and canvas.curves.isHidden()
    def unexpected(*args, **kwargs):
        raise AssertionError("Plot controls must not recalculate")

    monkeypatch.setattr(service, "generate", unexpected)
    action = window.analysis_figure_controls_action
    action.setChecked(True)
    assert not canvas.toolbar.isHidden() and not canvas.curves.isHidden()
    assert panel._canvas is canvas
    panel.select_history(0)
    assert not panel._canvas.toolbar.isHidden() and not panel._canvas.curves.isHidden()
    action.setChecked(False)
    assert panel._canvas.toolbar.isHidden() and panel._canvas.curves.isHidden()
    assert panel.capture_artifact() == state
