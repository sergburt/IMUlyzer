"""File-menu cleanup preserves the existing workspace entry points."""

from PySide6.QtWidgets import QApplication, QPushButton

from cervical_imu_lab.services import DemoWorkbenchAdapter
from cervical_imu_lab.ui.workbench import WorkbenchWindow


def test_file_menu_keeps_workspace_actions_in_their_existing_locations(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    window = WorkbenchWindow(adapter=DemoWorkbenchAdapter(), repo_root=tmp_path)
    try:
        removed = {
            "Import measurements…",
            "Export reproducibility bundle…",
            "Browse saved numerical results…",
            "Keep current preview in session",
        }
        labels = {action.text() for action in window.file_menu.actions()}
        assert not labels & removed
        assert "Save session" in labels
        assert "Export shared video measurements…" in labels
        assert "Deep verify saved RUNs…" in labels
        assert not any(
            button.text() == "Keep current preview in session"
            for button in window.findChildren(QPushButton)
        )

        exports = []
        window.runs_tab.exportRequested.connect(exports.append)
        monkeypatch.setattr(window, "_export", lambda _kind: None)
        for button in window.runs_tab.findChildren(QPushButton):
            if button.text() == "Reproducibility bundle…":
                button.click()
                break
        assert exports == ["bundle"]

        browsed = []
        monkeypatch.setattr(window.sessions, "browse_results", lambda: browsed.append(True))
        window.sessions.page.browse_results_button.click()
        assert browsed == [True]
    finally:
        window.close()
        app.processEvents()
