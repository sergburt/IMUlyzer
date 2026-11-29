"""Reusable explicit typed source selector; inventory changes never select a source."""

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import QComboBox

from .run_selector import RunSelector


class ResultSourceSelector(RunSelector):
    sourceSelected = Signal(object)

    def __init__(self, source_kind, parent=None):
        super().__init__(parent)
        self.source_kind = source_kind
        self.setMinimumContentsLength(24)
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.setAccessibleName(f"Exact {source_kind} result source")
        self.addItem("Select an exact saved result…", None)
        self.currentIndexChanged.connect(lambda _: self.sourceSelected.emit(self.currentData()))

    def set_sources(self, sources):
        """Rows: (stable ID, content SHA256, label); preserve exact selected identity."""
        selected = self.currentData()
        blocker = QSignalBlocker(self)
        self.clear()
        self.addItem("Select an exact saved result…", None)
        for identity, digest, label in sources:
            ref = {"kind": self.source_kind, "id": identity, "sha256": digest}
            self.addItem(label, ref)
            self.setItemData(self.count() - 1, f"{identity}\nSHA-256: {digest}", Qt.ItemDataRole.ToolTipRole)
        if selected:
            match = next((i for i in range(self.count()) if self.itemData(i) == selected), -1)
            if match < 0:
                self.addItem(f"Unavailable / changed: {selected['id']}", selected)
                match = self.count() - 1
            self.setCurrentIndex(match)
        del blocker

    def select_identity(self, identity, digest=None):
        for index in range(1, self.count()):
            ref = self.itemData(index)
            if ref["id"] == identity and (digest is None or ref["sha256"] == digest):
                self.setCurrentIndex(index)
                return True
        raise ValueError("The requested exact source is not registered in this workspace.")
