"""Launch layout overrides saved presentation without changing session semantics."""

import pytest

from cervical_imu_lab import __main__ as entrypoint
from cervical_imu_lab.services import DemoWorkbenchAdapter
from cervical_imu_lab.ui import workbench


@pytest.mark.parametrize("header_hidden", [False, True])
def test_launch_maximizes_and_hides_header_after_restoration(
    qapp, tmp_path, monkeypatch, header_hidden,
):
    adapter = DemoWorkbenchAdapter()
    window = workbench.WorkbenchWindow(adapter=adapter, repo_root=tmp_path)
    # These presentation values can come from an older session's saved layout.
    window.hide_top_bar_action.setChecked(header_hidden)
    window.showNormal()
    qapp.processEvents()
    assert not window.isMaximized()
    monkeypatch.setattr(workbench, "WorkbenchWindow", lambda **kwargs: window)

    assert workbench.run_workbench(adapter=adapter, repo_root=tmp_path) == 0
    qapp.processEvents()
    window._apply_initial_interface_size()
    qapp.processEvents()
    assert window.isMaximized()
    assert window.hide_top_bar_action.isChecked()
    assert window._top_header.isHidden()
    assert not window.menuBar().isHidden()
    assert not window.tabs.isHidden()

    # The startup choice is not a permanent lock on user-controlled layout.
    window.hide_top_bar_action.trigger()
    window.showNormal()
    qapp.processEvents()
    assert not window.hide_top_bar_action.isChecked()
    assert not window._top_header.isHidden()
    assert not window.isMaximized()
    window.close()
    qapp.processEvents()


def test_smoke_entrypoint_uses_same_startup_layout(qapp, tmp_path, monkeypatch):
    observed = []
    original = workbench.WorkbenchWindow.show_for_startup

    def capture(window):
        original(window)
        observed.append((window.isMaximized(), window.hide_top_bar_action.isChecked()))

    monkeypatch.setattr(workbench.WorkbenchWindow, "show_for_startup", capture)
    assert entrypoint.main(["--demo", "--repo-root", str(tmp_path), "--smoke-test"]) == 0
    assert observed == [(True, True)]
