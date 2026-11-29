"""Checked trial selection using the same interaction as Processing selectors."""

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtGui import QStandardItem

from .processing_estimators import EstimatorMultiSelect


class TrialMultiSelect(EstimatorMultiSelect):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.model().clear()
        self._source = None
        self._pending_checks = None
        self.setMinimumContentsLength(24)
        self.setSizeAdjustPolicy(self.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.setToolTip("Select trials from the saved RUN. All trials are selected by default.")
        self._update_summary()

    def set_trials(self, source, trials):
        trials = tuple(dict.fromkeys(trials))
        if source == self._source and trials == tuple(self.itemData(i) for i in range(self.count())):
            self._update_summary()
            return
        selected = self._pending_checks
        if selected is None and source == self._source:
            selected = dict.fromkeys(self.checked_data(), True)
        with QSignalBlocker(self):
            self.clear()
            for trial in trials:
                item = QStandardItem(trial)
                item.setData(trial, Qt.ItemDataRole.UserRole)
                item.setCheckable(True)
                item.setCheckState(Qt.CheckState.Checked if selected is None or selected.get(trial, False)
                                   else Qt.CheckState.Unchecked)
                self.model().appendRow(item)
            self._source = source
            if source is not None:
                self._pending_checks = None
            self._update_summary()

    def restore_control_state(self, state):
        """Keep deferred choices until the exact RUN inventory becomes available."""
        if state.get("kind") == "text":
            ids = [part.strip() for part in state.get("value", "").split(",") if part.strip()]
            checks = dict.fromkeys(ids, True) if ids else None
        else:
            entries = state.get("checked")
            checks = {entry.get("data") or entry["text"]: entry["checked"] for entry in entries} \
                if entries is not None else None
        self._pending_checks = checks
        self._source = None
        self.clear()
        # Retain the saved inventory for subsequent captures before the panel is shown.
        self.set_trials(None, checks or ())

    def _update_summary(self):
        count, total = len(self.checked_data()), self.count()
        text = "No trials available" if not total else (
            f"All {total} trials selected" if count == total else f"{count} of {total} trials selected")
        self.lineEdit().setText(text)
