"""Explicit processing branch selection; reconstruction controls stay independent."""

from PySide6.QtCore import QEvent, Qt, Signal
from PySide6.QtGui import QStandardItem, QStandardItemModel
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QWidget

from cervical_imu_lab.services.estimator_branches import BRANCH_LABELS


class EstimatorMultiSelect(QComboBox):
    selectionChanged = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setEditable(True)
        self.lineEdit().setReadOnly(True)
        self.setModel(QStandardItemModel(self))
        for key, label in BRANCH_LABELS.items():
            item = QStandardItem(label)
            item.setData(key, Qt.ItemDataRole.UserRole)
            item.setCheckable(True)
            item.setCheckState(Qt.CheckState.Checked if key == "causal_vqf" else Qt.CheckState.Unchecked)
            self.model().appendRow(item)
        # Own checkbox activation for the whole row. Combining view.pressed
        # with Qt's checkable delegate toggles indicator clicks twice.
        self.view().viewport().installEventFilter(self)
        self.view().installEventFilter(self)
        self._update_summary()

    def checked_data(self):
        return tuple(self.itemData(row) for row in range(self.count())
                     if self.model().item(row).checkState() == Qt.CheckState.Checked)

    def _toggle(self, index):
        if not index.isValid():
            return
        item = self.model().itemFromIndex(index)
        item.setCheckState(Qt.CheckState.Unchecked if item.checkState() == Qt.CheckState.Checked
                           else Qt.CheckState.Checked)
        self._update_summary()
        self.selectionChanged.emit()

    def eventFilter(self, watched, event):
        if watched is self.view().viewport():
            if event.type() == QEvent.Type.MouseButtonPress and event.button() == Qt.MouseButton.LeftButton:
                index = self.view().indexAt(event.position().toPoint())
                if index.isValid():
                    self.view().setCurrentIndex(index)
                    return True
            if event.type() == QEvent.Type.MouseButtonRelease and event.button() == Qt.MouseButton.LeftButton:
                self._toggle(self.view().indexAt(event.position().toPoint()))
                return True
        if watched in (self.view(), self.view().viewport()) and event.type() == QEvent.Type.KeyPress:
            if event.key() == Qt.Key.Key_Space:
                self._toggle(self.view().currentIndex())
                return True
        return super().eventFilter(watched, event)

    def _update_summary(self):
        self.lineEdit().setText(f"{len(self.checked_data())} of {self.count()} estimators selected")


class TrajectoryMultiSelect(EstimatorMultiSelect):
    """Display choices within one RUN, never independently named saved runs."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.model().clear()
        self.setObjectName("processingTrajectorySelection")
        self.setMinimumContentsLength(22)
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        for key, label in BRANCH_LABELS.items():
            for reconstruction, name in (("robust", "Robust spatial"), ("discrete", "Discrete baseline")):
                item = QStandardItem(f"{label} · {name}")
                item.setData(f"branch:{key}:{reconstruction}", Qt.ItemDataRole.UserRole)
                item.setCheckable(True)
                item.setCheckState(Qt.CheckState.Checked if reconstruction == "robust" or key == "causal_vqf"
                                   else Qt.CheckState.Unchecked)
                item.setEnabled(False)
                self.model().appendRow(item)
        item = QStandardItem("Video mapped trajectory")
        item.setData("video:shared:tracked", Qt.ItemDataRole.UserRole)
        item.setCheckable(True)
        item.setCheckState(Qt.CheckState.Unchecked)
        item.setEnabled(False)
        self.model().appendRow(item)
        self._update_summary()
        self.setToolTip("Select trajectories stored inside the displayed RUN. "
                        "Disabled choices were not computed in this RUN.")

    def set_available(self, branch_ids):
        for row in range(self.count()):
            item = self.model().item(row)
            if self.itemData(row).startswith("branch:"):
                item.setEnabled(self.itemData(row).split(":")[1] in branch_ids)
        self._update_summary()

    def checked_data(self):
        return tuple(self.itemData(row) for row in range(self.count())
                     if self.model().item(row).isEnabled()
                     and self.model().item(row).checkState() == Qt.CheckState.Checked)

    def _toggle(self, index):
        if index.isValid() and self.model().itemFromIndex(index).isEnabled():
            super()._toggle(index)

    def _update_summary(self):
        self.lineEdit().setText(f"{len(self.checked_data())} trajectories selected")


class ProcessingEstimatorControls(QWidget):
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(QLabel("Compute estimators"))
        self.selected = EstimatorMultiSelect()
        self.selected.setObjectName("processingEstimatorSelection")
        self.selected.setMinimumContentsLength(21)
        self.selected.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        row.addWidget(self.selected, 1)
        row.addWidget(QLabel("Primary"))
        self.primary = QComboBox()
        self.primary.setObjectName("processingPrimaryEstimator")
        self.primary.setMinimumContentsLength(24)
        self.primary.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        for key, label in BRANCH_LABELS.items():
            self.primary.addItem(label, key)
        row.addWidget(self.primary)
        self.selected.selectionChanged.connect(self.changed)
        self.primary.currentIndexChanged.connect(self.changed)
        self.setToolTip("One RUN stores selected estimator branches with identical per-trial axes. "
                        "Both discrete baseline and robust spatial reconstruction remain available.")

    def run_context(self):
        selected = self.selected.checked_data()
        primary = self.primary.currentData()
        if not selected or primary not in selected:
            raise ValueError("Select at least one estimator and include the chosen primary estimator")
        return {"selected": list(selected), "primary": primary}
