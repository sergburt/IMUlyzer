"""Batch membership plus an active comparison for inspecting its own settings."""

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtWidgets import QComboBox


class ComparisonFamilySelector(QComboBox):
    selectionChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._selecting = False
        self.setEditable(True)
        self.setMinimumContentsLength(18)
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.lineEdit().setReadOnly(True)
        self.lineEdit().installEventFilter(self)
        self.view().viewport().installEventFilter(self)
        self.view().installEventFilter(self)
        self.setToolTip(
            "Check comparisons to run separately for the same trials. "
            "The last checked comparison's settings are shown below."
        )

    def addItem(self, text, userData=None):  # noqa: N802
        super().addItem(text, userData)
        item = self.model().item(self.count() - 1)
        item.setCheckable(True)
        item.setCheckState(Qt.CheckState.Checked if self.count() == 1 else Qt.CheckState.Unchecked)
        self._summary()

    def checked_data(self):
        return tuple(
            str(self.itemData(row)) for row in range(self.count())
            if self.model().item(row).checkState() == Qt.CheckState.Checked
        )

    def set_checked_data(self, values):
        values = tuple(values)
        known = {str(self.itemData(i)) for i in range(self.count())}
        if len(values) != len(set(values)) or set(values) - known:
            raise ValueError("Unknown or duplicate comparison selection")
        for row in range(self.count()):
            self.model().item(row).setCheckState(
                Qt.CheckState.Checked if str(self.itemData(row)) in values else Qt.CheckState.Unchecked
            )
        self._summary()
        self.selectionChanged.emit()

    def setCurrentIndex(self, index):  # noqa: N802
        # Existing single-comparison actions and legacy session restoration keep
        # their meaning. Inspecting a row in a batch does not rewrite membership.
        single = not self._selecting and len(self.checked_data()) <= 1
        super().setCurrentIndex(index)
        if single and 0 <= index < self.count():
            self.set_checked_data((str(self.itemData(index)),))
        self._summary()

    def _toggle(self, row):
        if not 0 <= row < self.count():
            return
        item = self.model().item(row)
        checked = item.checkState() != Qt.CheckState.Checked
        item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
        self._selecting = True
        try:
            self.setCurrentIndex(row)
        finally:
            self._selecting = False
        self._summary()
        self.selectionChanged.emit()

    def _summary(self):
        selected = self.checked_data()
        label = self.itemText(self.currentIndex()) if self.currentIndex() >= 0 else ""
        self.lineEdit().setText(
            label if len(selected) == 1 and str(self.currentData()) in selected
            else f"{len(selected)} selected · editing {label}"
        )

    def hidePopup(self):  # noqa: N802
        super().hidePopup()
        self._summary()

    def eventFilter(self, watched, event):  # noqa: N802
        if watched is self.lineEdit() and event.type() == QEvent.Type.MouseButtonRelease:
            self.showPopup()
            return True
        if watched is self.view().viewport() and event.type() == QEvent.Type.MouseButtonRelease:
            self._toggle(self.view().indexAt(event.position().toPoint()).row())
            return True
        if (watched is self.view() and event.type() == QEvent.Type.KeyPress
                and event.key() == Qt.Key.Key_Space):
            self._toggle(self.view().currentIndex().row())
            return True
        return super().eventFilter(watched, event)
