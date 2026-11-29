"""The removed Methods feature must not be loaded by the application."""

from importlib.util import find_spec

import pytest
from test_session_controller import window  # noqa: F401


def test_shape_feature_is_absent_from_app(window):  # noqa: F811
    assert not hasattr(window.methods_workspace, "shape_diagnostics")
    assert find_spec("cervical_imu_lab.ui.shape_diagnostics") is None
    assert find_spec("cervical_imu_lab.services.shape_diagnostics") is None
    views = window.methods_workspace.views
    assert [views.tabText(i) for i in range(views.count())] == [
        "Parameter sensitivity", "Compare saved runs", "Timing Sensitivity",
    ]
    assert "shape_diagnostics" not in window.sessions._consolidated_state()


@pytest.mark.parametrize("state, expected", [
    ({"methods_view": 0}, "Parameter sensitivity"),
    ({"methods_view": 1}, "Compare saved runs"),
    ({"methods_view": 2}, "Parameter sensitivity"),
    ({"methods_view": 3}, "Timing Sensitivity"),
    ({"methods_view": 2, "methods_view_name": "Timing Sensitivity"}, "Timing Sensitivity"),
])
def test_methods_tab_migrates_by_name_without_reusing_removed_index(window, state, expected):  # noqa: F811
    workspace = window.methods_workspace
    workspace.restore_view(state)
    assert workspace.views.tabText(workspace.views.currentIndex()) == expected


def test_timing_tab_roundtrips_new_session(window, qtbot):  # noqa: F811
    assert window.sessions.new("Timing view", "imu")
    window.tabs.setCurrentWidget(window.methods_workspace)
    deferred = window._deferred_workspace
    if deferred is not None:
        deferred.request("methods")
        qtbot.waitUntil(lambda: not deferred.busy, timeout=15000)
        assert deferred.ready("methods"), deferred.errors
    window.methods_workspace.open_view("timing_sensitivity")
    assert window.sessions._consolidated_state()["methods_view_name"] == "Timing Sensitivity"
    assert window.sessions.save()
    payload, _, _ = window.sessions.store.load_snapshot(window.sessions.record["session_id"])
    assert payload["domain"]["consolidated_views"]["methods_view_name"] == "Timing Sensitivity"
    assert payload["settings"]["_consolidated_controls"]["methods"]["views"]["text"] == "Timing Sensitivity"
    assert window.sessions.open(window.sessions.record["session_id"])
    deferred = window._deferred_workspace
    assert deferred.payload["domain"]["consolidated_views"]["methods_view_name"] == "Timing Sensitivity"
    deferred.request("methods")
    qtbot.waitUntil(lambda: not deferred.busy, timeout=15000)
    assert deferred.ready("methods"), deferred.errors
    workspace = window.methods_workspace
    assert workspace.views.currentWidget() is workspace.timing_sensitivity
