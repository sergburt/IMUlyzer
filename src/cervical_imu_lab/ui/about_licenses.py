"""Offline application and third-party licence viewer."""

from html import escape
import json
import sys
from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from cervical_imu_lab import __version__

MAX_NOTICE_BYTES = 2 * 1024 * 1024
NOTICE_TEXT_SUFFIXES = {
    "",
    ".md",
    ".txt",
    ".rst",
    ".json",
    ".runtime",
    ".bsd",
    ".python",
    ".external",
    ".markdown-it",
    ".apache",
    ".lgpl",
    ".minpack",
    ".ijg",
    ".gl2ps",
    ".mit",
    ".freetype",
    ".readme",
    ".nanorange",
    ".mpl2",
}


def readable_notice(path: Path, root: Path) -> bool:
    """Keep navigation local and never decode archives, fonts or DLLs as text."""
    return (
        path.is_file()
        and path.resolve().is_relative_to(root)
        and path.suffix.lower() in NOTICE_TEXT_SUFFIXES
        and path.stat().st_size <= MAX_NOTICE_BYTES
    )


def license_root() -> Path:
    # Both standalone build scripts put the evidence beside the executable.
    if getattr(sys, "frozen", False) or "__compiled__" in globals():
        return Path(sys.executable).resolve().parent / "licensing"
    return Path(__file__).resolve().parents[3] / "licensing"


class AboutLicensesDialog(QDialog):
    def __init__(self, parent=None, *, root: Path | None = None):
        super().__init__(parent)
        self.setWindowTitle("About IMUlyzer")
        self.setProperty("sessionTransient", True)
        self.resize(1000, 740)
        self.root = (root or license_root()).resolve()
        layout = QVBoxLayout(self)
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs)
        about = QLabel(
            f"IMUlyzer {__version__}\n\nScientific IMU and video analysis.\n\n"
            "Application and tracking-worker code: Apache License 2.0.\n"
            "Copyright 2026 Sergejs Burtovojs.\n\n"
            "Application author, licensor and distributor: Sergejs Burtovojs.\n"
            "Package notices and corresponding-source delivery: Sergejs Burtovojs.\n\n"
            "This application uses Qt/PySide6, FFmpeg and other third-party software.\n"
            "Each component retains its own copyright and license.\n"
            "Licenses and Source obligations describe the included notices, source archives\n"
            "and your rights to use, modify and redistribute covered components.\n\n"
            "Research software for external sensor and video analysis.\n"
            "It does not establish vertebral motion or clinical diagnostic validity."
        )
        about.setWordWrap(True)
        self.tabs.addTab(about, "About")
        page = QWidget()
        row = QHBoxLayout(page)
        self.files = QListWidget()
        self.files.setMaximumWidth(360)
        self.text = QTextBrowser()
        self.text.setOpenLinks(False)
        self.text.setOpenExternalLinks(False)
        self.text.anchorClicked.connect(self._follow_link)
        row.addWidget(self.files)
        row.addWidget(self.text, 1)
        self.tabs.addTab(page, "Licenses")
        self.sources = QTextBrowser()
        self.sources.setOpenLinks(False)
        self.sources.setOpenExternalLinks(False)
        self.sources.anchorClicked.connect(lambda url: self._follow_link(url, base=self.root))
        self.tabs.addTab(self.sources, "Source obligations")
        self._catalog_encodings = {}
        package = self.root.parent.parent if self.root.parent.name == "app" else self.root.parent
        catalog = package / "licenses" / "catalog.json"
        self._source_dir = None
        if root is None and catalog.is_file():
            data = json.loads(catalog.read_text(encoding="utf-8"))
            self.paths = []
            for entry in data["documents"]:
                path = (package / entry["path"]).resolve()
                if not path.is_relative_to(package.resolve()) or not path.is_file():
                    raise ValueError("Invalid license catalog entry")
                self.paths.append(path)
                self._catalog_encodings[path] = entry["encoding"]
                item_label = entry["title"]
                self.files.addItem(item_label)
                self.files.item(self.files.count()-1).setToolTip("\n".join(entry["origins"]))
            self._current_directory = package
            self.files.currentRowChanged.connect(self._show_file)
            self.files.setCurrentRow(0)
            source_dir = (package / data["sources"]).resolve()
            if source_dir.is_dir() and source_dir.is_relative_to(package.resolve()):
                self._source_dir = source_dir
            self.sources.setHtml("<h2>Library sources</h2><p>Open the source archives in "
                "<a href='sources:folder'>File Explorer</a>.</p><p>" + escape(str(source_dir)) +
                "</p><p>See Library sources and replacement in the Licenses tab for build and relinking instructions.</p>")
            buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
            buttons.rejected.connect(self.close)
            layout.addWidget(buttons)
            return
        source = self.root / "THIRD_PARTY_SOURCES.md"
        if source.is_file():
            self.sources.setMarkdown(source.read_text(encoding="utf-8"))
        else:
            self.sources.setPlainText(
                "Source-delivery documentation is missing from this installation.\n"
                "Restore the complete package supplied by Sergejs Burtovojs."
            )
        candidates = [self.root / name for name in (
            "THIRD_PARTY_NOTICES.md", "APPLICATION_LICENSE.txt", "APPLICATION_NOTICE.txt",
            "LICENSE_SCOPE.md", "GPU_RUNTIME_TERMS.md", "THIRD_PARTY_SOURCES.md",
        )]
        # A release supplies an explicit index of recipient documents and complete
        # upstream notices. Internal audit worklists are not user documentation.
        index = self.root / "license-index.json"
        self.index_error = ""
        if index.is_file():
            try:
                entries = json.loads(index.read_text(encoding="utf-8"))["files"]
                if not isinstance(entries, list) or any(not isinstance(p, str) for p in entries):
                    raise ValueError("Invalid file list")
                indexed = [(self.root / entry).resolve() for entry in entries]
                if any(not readable_notice(p, self.root) for p in indexed):
                    raise ValueError("Missing or invalid notice")
                candidates.extend(indexed)
            except (OSError, ValueError, KeyError, TypeError):
                self.index_error = "The license index is damaged. Restore the complete application package."
        else:
            for folder in ("licenses", "release-review", "non-neural-review"):
                candidates.extend(sorted((self.root / folder).rglob("*")))
        self.paths = list(dict.fromkeys(file for file in candidates if readable_notice(file, self.root)))
        self._current_directory = self.root
        self.files.addItems([file.relative_to(self.root).as_posix() for file in self.paths])
        self.files.currentRowChanged.connect(self._show_file)
        if self.paths:
            self.files.setCurrentRow(0)
        else:
            self.text.setPlainText(
                "License files are missing from this installation.\n"
                "Restore the complete package supplied by Sergejs Burtovojs before redistribution."
            )
        if self.index_error:
            layout.addWidget(QLabel(self.index_error))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.close)
        layout.addWidget(buttons)

    def _show_file(self, index):
        if not 0 <= index < len(self.paths):
            return
        path = self.paths[index]
        self._current_directory = path.parent
        encoding = self._catalog_encodings.get(path, "utf-8-sig")
        try:
            value = path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            value = path.read_text(encoding="cp1252", errors="replace")
        if path.suffix.lower() == ".md":
            self.text.setMarkdown(value)
        else:
            self.text.setPlainText(value)

    def _follow_link(self, url: QUrl, *, base: Path | None = None):
        # Only known local evidence files can be opened; external links are inert.
        if url.toString() == "sources:folder" and self._source_dir is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._source_dir)))
            return
        if not url.isRelative():
            return
        path = ((base or self._current_directory) / url.path()).resolve()
        if readable_notice(path, self.root) and path in self.paths:
            self.files.setCurrentRow(self.paths.index(path))
            self.tabs.setCurrentIndex(1)
