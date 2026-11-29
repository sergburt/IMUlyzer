"""Menu categories stay clickable through session replacement and startup."""

from PySide6.QtCore import Qt
from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import QApplication
from test_workspace_transaction import window  # noqa: F401

from cervical_imu_lab.services import DemoWorkbenchAdapter
from cervical_imu_lab.ui.interface_scale import SCALE_PRESETS
from cervical_imu_lab.ui.workbench import WorkbenchWindow


def assert_menus(window, qtbot):  # noqa: F811
    qtbot.wait(80)
    qtbot.waitUntil(lambda: not window.chrome._layout_timer.isActive(), timeout=3000)
    menu = window.menuBar()
    actions = menu.actions()
    assert [a.text() for a in actions] == ["&File", "&View", "&Help"]
    for action in actions:
        rect = menu.actionGeometry(action)
        assert menu.rect().contains(rect), str((
            window.interface_scale.percent, action.text(), rect, menu.rect(), menu.font().pointSizeF(),
            window._session_restoring, getattr(window.chrome, "_workspace_suspended", False),
            window.chrome._layout_timer.isActive(), window.chrome._layout_timer.signalsBlocked(),
            menu.minimumHeight(), window._menu_row.minimumHeight()))
        assert not rect.isEmpty(), (action.text(), rect, window.chrome.bar.geometry())
        assert not rect.intersects(window.chrome.bar.geometry()), (
            action.text(), rect, window.chrome.bar.geometry())
        assert menu.actionAt(rect.center()) is action
        child = menu.childAt(rect.center())
        assert child is None, (action.text(), child, window.chrome.bar.geometry())
        popup = action.menu()
        qtbot.mouseClick(menu, Qt.MouseButton.LeftButton, pos=rect.center())
        qtbot.waitUntil(popup.isVisible, timeout=1000)
        qtbot.keyClick(popup, Qt.Key.Key_Escape)
        menu.setActiveAction(None)


def test_menus_survive_save_open_and_startup(window, qtbot, tmp_path):  # noqa: F811
    QFontDatabase.addApplicationFont("C:/Windows/Fonts/segoeui.ttf")
    window.resize(1536, 900)
    window.show()
    assert_menus(window, qtbot)
    assert window.sessions.save()
    session_id = window.sessions.record["session_id"]
    assert window.sessions.open(session_id)
    window.show_for_startup()
    assert_menus(window, qtbot)
    for percent in (*SCALE_PRESETS, 100):
        window.interface_scale.set_percent(percent)
        assert_menus(window, qtbot)
    # Force a style re-polish after saved-session widgets replace the originals.
    for name in ("Windows", "Fusion"):
        QApplication.setStyle(name)
        window.interface_scale.apply(force=True)
        assert_menus(window, qtbot)
    # A real cold start must also keep the menus outside restored workspace data.
    cold = WorkbenchWindow(DemoWorkbenchAdapter(), tmp_path,
                           session_root=tmp_path / "sessions", restore_session=True)
    qtbot.addWidget(cold)
    cold.sessions.can_close = lambda: True
    cold.sessions.timer.stop()
    cold.sessions.recovery_timer.stop()
    try:
        cold.show_for_startup()
        assert cold.sessions.record["session_id"] == session_id
        assert_menus(cold, qtbot)
        qtbot.keyClick(cold, Qt.Key.Key_F, modifier=Qt.KeyboardModifier.AltModifier)
        qtbot.waitUntil(cold.file_menu.isVisible, timeout=1000)
        qtbot.keyClick(cold.file_menu, Qt.Key.Key_Escape)
        assert cold.grab().save(str(tmp_path / "menus-after-cold-start.png"))
    finally:
        cold.close()
