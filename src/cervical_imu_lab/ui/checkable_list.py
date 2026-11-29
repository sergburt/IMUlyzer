"""Always-open checkbox list for estimator visibility, not cohort membership."""

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import QListWidget, QListWidgetItem


class CheckableList(QListWidget):
    checksChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.itemChanged.connect(lambda *_: self.checksChanged.emit())
        self.setMinimumHeight(70)

    def add_check_item(self, label, value, *, checked=True):
        with QSignalBlocker(self):
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, value)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
            self.addItem(item)

    def checked_data(self):
        return tuple(
            self.item(i).data(Qt.ItemDataRole.UserRole)
            for i in range(self.count())
            if self.item(i).checkState() == Qt.CheckState.Checked
        )

    def set_all_checked(self, checked):
        with QSignalBlocker(self):
            for index in range(self.count()):
                self.item(index).setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
        self.checksChanged.emit()
