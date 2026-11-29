"""Shared Methods/Publication controls for views of an existing parameter grid."""

from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QWidget

from cervical_imu_lab.estimation.comparison_specs import GRID_HUBER_DEG, GRID_SPATIAL_LAMBDA, GRID_TAU_ACC_S
from cervical_imu_lab.services.sensitivity_views import SensitivitySlice


class SensitivityControls(QWidget):
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("sensitivityViewControls")
        self.setProperty("sessionTransient", True)  # Typed owner state, not duplicate generic controls.
        self._restoring = False
        self._tau_values = GRID_TAU_ACC_S
        self._lambda_values = GRID_SPATIAL_LAMBDA
        self._huber_values = GRID_HUBER_DEG
        self._tau_applicable = True
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.view = QComboBox()
        self.view.addItems(("Joint effects", "Single-parameter effects"))
        self.vary = QComboBox()
        self.vary.addItem("Vary smoothing λ", "spatial_lambda")
        self.vary.addItem("Vary Huber", "huber_threshold_deg")
        self.tau = QComboBox()
        for value in GRID_TAU_ACC_S:
            self.tau.addItem(f"τAcc {value:g} s", value)
        self.tau.setCurrentIndex(1)
        self.fixed_label = QLabel()
        self.fixed = QComboBox()
        for widget in (self.view, self.vary, self.tau, self.fixed_label, self.fixed):
            row.addWidget(widget)
        row.addStretch(1)
        self.view.currentIndexChanged.connect(self._changed)
        self.vary.currentIndexChanged.connect(self._fixed_choices)
        self.tau.currentIndexChanged.connect(self._changed)
        self.fixed.currentIndexChanged.connect(self._changed)
        self._fixed_choices()

    def _fixed_choices(self, *_):
        smoothing = self.vary.currentData() == "spatial_lambda"
        with QSignalBlocker(self.fixed):
            self.fixed.clear()
            for value in self._huber_values if smoothing else self._lambda_values:
                self.fixed.addItem(f"{value:g}" + ("°" if smoothing else ""), value)
            self.fixed.setCurrentIndex(min(1, self.fixed.count() - 1))
        self.fixed_label.setText("Fixed Huber" if smoothing else "Fixed λ")
        self._changed()

    def set_grid(self, configurations):
        """Populate slice coordinates from the displayed evidence, not draft defaults."""
        cells = [item.grid_cell for item in configurations if item.grid_cell is not None]
        if not cells:
            return
        from cervical_imu_lab.estimation.comparison_specs import OrientationEstimator

        self._tau_applicable = all(
            item.orientation in {OrientationEstimator.CAUSAL_VQF_6D, OrientationEstimator.OFFLINE_VQF}
            for item in configurations
        )
        old_tau, old_fixed = self.tau.currentData(), self.fixed.currentData()
        self._tau_values = tuple(sorted({cell.tau_acc_s for cell in cells}))
        self._lambda_values = tuple(sorted({cell.spatial_lambda for cell in cells}))
        self._huber_values = tuple(sorted({cell.huber_threshold_deg for cell in cells}))
        self._restoring = True
        try:
            with QSignalBlocker(self.tau):
                self.tau.clear()
                for value in self._tau_values:
                    self.tau.addItem(
                        f"τAcc {value:g} s" if self._tau_applicable else "τAcc not applicable", value
                    )
                self.tau.setCurrentIndex(max(0, self.tau.findData(old_tau)))
                self.tau.setEnabled(self._tau_applicable)
            self._fixed_choices()
            self.fixed.setCurrentIndex(max(0, self.fixed.findData(old_fixed)))
        finally:
            self._restoring = False

    def _changed(self, *_):
        for widget in (self.vary, self.tau, self.fixed_label, self.fixed):
            widget.setVisible(self.view.currentIndex() == 1)
        if not self._restoring:
            self.changed.emit()

    def selection(self):
        if self.view.currentIndex() == 0:
            return None
        return SensitivitySlice(
            self.vary.currentData(), self.tau.currentData(), self.fixed.currentData()
        ).to_dict()

    def set_selection(self, selection):
        parsed = SensitivitySlice(**selection) if selection is not None else None
        self._restoring = True
        try:
            self.view.setCurrentIndex(1 if parsed else 0)
            if parsed:
                self.vary.setCurrentIndex(self.vary.findData(parsed.vary))
                self.tau.setCurrentIndex(self.tau.findData(parsed.tau_acc_s))
                self.fixed.setCurrentIndex(self.fixed.findData(parsed.fixed_value))
            self._changed()
        finally:
            self._restoring = False
