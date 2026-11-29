"""Large, modeless, offline help. No scientific workspace is touched by navigation."""

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut, QTextCursor
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
)

from cervical_imu_lab import __version__

from .user_guide_content import PAGES, page_html


class UserGuideDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("userGuideDialog")
        self.setProperty("sessionTransient", True)
        self.setWindowTitle(f"IMUlyzer {__version__} — User’s Guide")
        self.setWindowModality(Qt.WindowModality.NonModal)
        self.setWindowFlag(Qt.WindowType.WindowMaximizeButtonHint, True)
        self.setSizeGripEnabled(True)
        self.setMinimumSize(540, 360)
        available = self.screen().availableGeometry()
        self.resize(min(1180, int(available.width() * 0.9)),
                    min(860, int(available.height() * 0.9)))
        self._last_query = ""
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 12)
        search_row = QHBoxLayout()
        search_label = QLabel("Search guide")
        self.search = QLineEdit()
        self.search.setObjectName("userGuideSearch")
        self.search.setPlaceholderText("Search all tabs… (Ctrl+F)")
        self.search.setClearButtonEnabled(True)
        search_label.setBuddy(self.search)
        self.find_button = QPushButton("Find next")
        self.find_button.setAutoDefault(False)
        search_row.addWidget(search_label)
        search_row.addWidget(self.search, 1)
        search_row.addWidget(self.find_button)
        layout.addLayout(search_row)
        self.tabs = QTabWidget()
        self.tabs.setObjectName("userGuideTabs")
        self.tabs.setStyleSheet("QTabBar::tab { min-width: 0px; padding: 9px 12px; }")
        self.tabs.setUsesScrollButtons(True)
        self.tabs.setDocumentMode(True)
        self.pages = []
        for page in PAGES:
            browser = QTextBrowser()
            browser.setObjectName(f"guide_{page.key}")
            browser.setAccessibleName(f"User's Guide: {page.title}")
            browser.setOpenLinks(False)
            browser.setOpenExternalLinks(False)
            browser.setStyleSheet("QTextBrowser { background: white; border: 1px solid #d7e2ed; }")
            browser.document().setDocumentMargin(24)
            browser.setHtml(page_html(page))
            browser.anchorClicked.connect(self._follow_link)
            self.pages.append(browser)
            self.tabs.addTab(browser, page.title)
        layout.addWidget(self.tabs, 1)
        footer = QHBoxLayout()
        self.search_status = QLabel("Offline guide · no session changes · Esc to close")
        self.search_status.setWordWrap(True)
        footer.addWidget(self.search_status, 1)
        close_buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        close_buttons.button(QDialogButtonBox.StandardButton.Close).setAutoDefault(False)
        close_buttons.rejected.connect(self.reject)
        footer.addWidget(close_buttons)
        layout.addLayout(footer)
        self.find_button.clicked.connect(self.find_next)
        self.search.returnPressed.connect(self.find_next)
        self.search.textChanged.connect(self._reset_search)
        self.find_shortcut = QShortcut(QKeySequence.StandardKey.Find, self)
        self.find_shortcut.activated.connect(self.focus_search)

    def focus_search(self):
        self.search.setFocus()
        self.search.selectAll()

    def _reset_search(self):
        self._last_query = ""
        self.search_status.setText("Press Enter to search all tabs.")

    def _follow_link(self, url):
        if url.scheme() == "help" and url.path() in {"licenses", "sources"}:
            window = self.parentWidget()
            if window is not None and hasattr(window, "_show_about_licenses"):
                window._show_about_licenses()
                window._about_licenses_dialog.tabs.setCurrentIndex(1 if url.path() == "licenses" else 2)
            return
        if url.scheme() != "guide":
            return
        for index, page in enumerate(PAGES):
            if page.key == url.path():
                self.tabs.setCurrentIndex(index)
                self.pages[index].moveCursor(QTextCursor.MoveOperation.Start)
                return

    def find_next(self):
        query = self.search.text().strip()
        if not query:
            self.search_status.setText("Enter a word or phrase to search all tabs.")
            return
        current = self.tabs.currentIndex()
        # Search the rest of this page, then the other tabs, then wrap to its start.
        for offset in range(len(self.pages) + 1):
            index = (current + offset) % len(self.pages)
            browser = self.pages[index]
            if offset or query != self._last_query:
                browser.moveCursor(QTextCursor.MoveOperation.Start)
            if browser.find(query):
                self.tabs.setCurrentIndex(index)
                browser.ensureCursorVisible()
                self.search_status.setText(f"Found in {PAGES[index].title} · Enter for next match")
                self._last_query = query
                return
        self._last_query = query
        self.search_status.setText(f'No matches for “{query}”.')
