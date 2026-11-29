"""Offline guide accessibility, navigation and separation from scientific state."""

from html.parser import HTMLParser
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QTextTable

from cervical_imu_lab import __version__
from cervical_imu_lab.ui.user_guide import UserGuideDialog
from cervical_imu_lab.ui.user_guide_content import PAGES


def test_user_guide_covers_workbench_and_mapping_workflow() -> None:
    from cervical_imu_lab.ui import WorkbenchWindow

    app_root = Path(__file__).resolve().parents[1]
    guide = (app_root / "docs" / "USER_GUIDE.md").read_text(encoding="utf-8")
    for title in WorkbenchWindow.TAB_TITLES:
        assert title in guide
    assert "S1→S8/C7" in guide
    assert "reverse_sensor_assignment: False" in guide
    assert "before closing the app" in guide
    assert "DTW adapter is not implemented" in guide
    assert "One dot is one trial" in guide
    assert "Combined · both directions" in guide


def test_guide_retains_prediction_plausibility_review_guidance():
    app_root = Path(__file__).resolve().parents[1]
    guide = (app_root / "docs" / "USER_GUIDE.md").read_text(encoding="utf-8")
    video = next(page.body for page in PAGES if page.key == "video")
    for content in (guide, video):
        assert "Plausibility settings" in content
        assert "Check saved predictions" in content


def test_guide_is_user_focused_and_preserves_setup_result_distinction():
    guide = (Path(__file__).resolve().parents[1] / "docs" / "USER_GUIDE.md").read_text(encoding="utf-8")
    assert "article" not in {page.key for page in PAGES}
    assert "## Article" not in guide
    assert "(#article)" not in guide
    assert f"IMUlyzer {__version__}" in guide
    overview = next(page.body for page in PAGES if page.key == "overview")
    for term in ("saved results", "same calculation", "different parameters", "Compare saved runs"):
        assert term in overview
        assert term in guide
    for term in (".processingsetup.json", ".videosetup.json"):
        assert term in guide
        assert term in "".join(page.body for page in PAGES)
    video = next(page.body for page in PAGES if page.key == "video")
    assert "3D CAD registration" in video
    assert "no tracking arrays" in video
    processing = next(page.body for page in PAGES if page.key == "processing")
    assert "no calculated results or calibration acceptance evidence" in processing
    assert "loading does not start calculations" in processing


def test_guide_uses_current_calibration_and_session_controls():
    data = next(page.body for page in PAGES if page.key == "data")
    for control in ("Window start (trial-relative)", "Window end (trial-relative)",
                    "Validate in Processing", "Find candidates · unavailable"):
        assert control in data
    assert "is disabled" in data
    assert "requests automatic candidate selection again" not in data
    sessions = next(page.body for page in PAGES if page.key == "sessions")
    assert "not automatically opened" in sessions
    assert "Rename…" in sessions
    assert "entire revision history" in sessions


def test_guide_has_all_workflow_tabs_and_text_flowchart(qtbot):
    guide = UserGuideDialog()
    qtbot.addWidget(guide)
    assert [guide.tabs.tabText(i) for i in range(guide.tabs.count())] == [
        "Overview", "Sessions", "Data", "Video", "Processing", "3D", "Methods",
        "Analysis", "Troubleshooting",
    ]
    assert f"IMUlyzer {__version__}" in guide.windowTitle()
    assert all(f"IMUlyzer {__version__}" in page.toPlainText() for page in guide.pages)
    assert guide.tabs.currentIndex() == 0
    assert not guide.isModal()
    assert guide.property("sessionTransient")
    assert all(page.isReadOnly() and not page.openExternalLinks() for page in guide.pages)
    overview = guide.pages[0]
    tables = [frame for frame in overview.document().rootFrame().childFrames()
              if isinstance(frame, QTextTable)]
    assert any(table.rows() >= 6 and table.columns() == 2 for table in tables)
    assert "Saved-results path" in overview.toPlainText()
    assert "Recalculation path" in overview.toPlainText()


def test_search_crosses_tabs_wraps_and_handles_missing_text(qtbot):
    guide = UserGuideDialog()
    qtbot.addWidget(guide)
    guide.search.setText("616 attempts")
    guide.find_next()
    assert guide.tabs.tabText(guide.tabs.currentIndex()) == "Methods"
    assert guide.tabs.currentWidget().textCursor().selectedText() == "616 attempts"
    guide.find_next()  # Single occurrence wraps back to itself.
    assert guide.tabs.currentWidget().textCursor().selectedText() == "616 attempts"
    guide.search.setText("no-such-guide-term-192837")
    guide.find_next()
    assert "No matches" in guide.search_status.text()
    guide.search.clear()
    guide.find_next()
    assert "Enter a word" in guide.search_status.text()


def test_internal_links_and_keyboard_search(qtbot):
    guide = UserGuideDialog()
    qtbot.addWidget(guide)
    guide.show()
    guide._follow_link(QUrl("guide:processing"))
    assert guide.tabs.tabText(guide.tabs.currentIndex()) == "Processing"
    guide._follow_link(QUrl("https://example.com"))
    assert guide.tabs.tabText(guide.tabs.currentIndex()) == "Processing"
    guide._follow_link(QUrl("guide:article"))  # Removed page is not navigable.
    assert guide.tabs.tabText(guide.tabs.currentIndex()) == "Processing"
    guide.focus_search()
    guide.search.setText("616 attempts")
    qtbot.keyClick(guide.search, Qt.Key.Key_Return)
    assert guide.tabs.tabText(guide.tabs.currentIndex()) == "Methods"
    assert guide.isVisible()  # Enter must not activate the Close button.
    qtbot.keyClick(guide, Qt.Key.Key_Escape)
    assert not guide.isVisible()


def test_content_links_and_scientific_boundaries():
    class Links(HTMLParser):
        def __init__(self):
            super().__init__()
            self.links = []

        def handle_starttag(self, tag, attrs):
            if tag == "a":
                self.links.append(dict(attrs)["href"])

    parser = Links()
    for page in PAGES:
        parser.feed(page.body)
    assert all(link in ({f"guide:{page.key}" for page in PAGES} | {"help:licenses", "help:sources"}) for link in parser.links)
    methods = next(page.body for page in PAGES if page.key == "methods")
    assert "no visible\nestimator selector" in methods
    assert "original parent" in methods
    assert "Causal VQF" in methods
    analysis = next(page.body for page in PAGES if page.key == "analysis")
    assert "Article/Supplementary" in analysis
    assert "A3.1–A3.6" in analysis and "A5.1–A5.6" in analysis
    assert "Figure_S1.tiff … Figure_S12.tiff" in analysis
    assert "combined A3/A5" in analysis
    assert "Apply cohort / visibility" in analysis
    assert "latest retained parameter study" in analysis
    assert "latest saved timing sweep" in analysis


def test_pages_reflow_in_a_smaller_window(qtbot):
    guide = UserGuideDialog()
    qtbot.addWidget(guide)
    guide.resize(650, 500)
    guide.show()
    for index, page in enumerate(guide.pages):
        guide.tabs.setCurrentIndex(index)
        qtbot.wait(5)
        assert page.horizontalScrollBar().maximum() == 0, PAGES[index].title


def test_help_menu_reuses_dialog_without_changing_session(qtbot, tmp_path):
    from cervical_imu_lab.services import DemoWorkbenchAdapter
    from cervical_imu_lab.ui.session_widget_state import control_inventory
    from cervical_imu_lab.ui.workbench import WorkbenchWindow

    window = WorkbenchWindow(adapter=DemoWorkbenchAdapter(), repo_root=tmp_path)
    qtbot.addWidget(window)
    window.show()
    qtbot.wait(50)
    before = window.sessions.signature()
    dirty_before = window.sessions.dirty
    selected_before = window.tabs.currentIndex()
    assert window.help_menu.actions()[0] is window.user_guide_action
    assert window.user_guide_action.shortcut().toString() == "F1"
    window.user_guide_action.trigger()
    guide = window._user_guide_dialog
    assert guide.isVisible()
    assert guide not in control_inventory(window).values()
    assert not any(widget in guide.findChildren(type(guide.search))
                   for widget in control_inventory(window).values())
    guide.search.setText("calibration")
    guide.find_next()
    guide.reject()
    window.user_guide_action.trigger()
    assert window._user_guide_dialog is guide
    assert guide.isVisible()
    assert window.tabs.currentIndex() == selected_before
    assert window.sessions.signature() == before
    assert window.sessions.dirty == dirty_before
    guide.reject()
    window.close()
