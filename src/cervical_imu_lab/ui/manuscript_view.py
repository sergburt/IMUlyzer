"""Read the completed manuscript export in the Analysis workspace at vector resolution."""

import json

from PySide6.QtCore import QPointF, Qt
from PySide6.QtPdf import QPdfDocument
from PySide6.QtPdfWidgets import QPdfView
from PySide6.QtWidgets import QComboBox, QDialog, QLabel, QVBoxLayout


class ManuscriptView(QDialog):
    def __init__(self, path, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.setWindowTitle("Exported manuscript figures")
        self.resize(900, 850)
        manifest = json.loads((path.parent / "manifest.json").read_text(encoding="utf-8"))
        entries = [e for e in manifest["figures"] if e["status"] == "exported"]
        if path.name == "Figures_3-10.pdf":
            entries = [e for e in entries if e["number"] >= 3]
        self.document = QPdfDocument(self)
        if self.document.load(str(path)) != QPdfDocument.Error.None_:
            raise ValueError(f"Could not open the exported manuscript PDF at {path}")
        if self.document.pageCount() != len(entries):
            raise ValueError("The PDF page count differs from the export manifest")
        self.selector = QComboBox()
        self.selector.addItems([f"Figure {e['number']} · {e['title']}" for e in entries])
        self.view = QPdfView(self)
        self.view.setDocument(self.document)
        self.view.setZoomMode(QPdfView.ZoomMode.FitInView)
        self.caption = QLabel()
        self.caption.setWordWrap(True)
        self.caption.setTextFormat(Qt.TextFormat.PlainText)
        layout = QVBoxLayout(self)
        layout.addWidget(self.selector)
        layout.addWidget(self.view, 1)
        layout.addWidget(self.caption)

        def show_page(index):
            self.view.pageNavigator().jump(index, QPointF(), 0)
            self.caption.setText(entries[index]["caption"])

        self.selector.currentIndexChanged.connect(show_page)
        show_page(0)

