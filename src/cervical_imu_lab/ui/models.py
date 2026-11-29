"""Qt models for trial and immutable run catalogues."""

from __future__ import annotations

from collections.abc import Sequence

from PySide6.QtCore import QAbstractTableModel, QEvent, QModelIndex, QPointF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QApplication, QStyle, QStyledItemDelegate, QStyleOptionViewItem

from cervical_imu_lab.services import RunResult, TrialRecord

from .style import COLORS


class CenteredCheckDelegate(QStyledItemDelegate):
    """Use identical centered indicator geometry for painting and mouse input."""

    def indicator_rect(self, option, index):
        painted = QStyleOptionViewItem(option)
        self.initStyleOption(painted, index)
        style = painted.widget.style() if painted.widget else QApplication.style()
        rect = style.subElementRect(QStyle.SubElement.SE_ItemViewItemCheckIndicator, painted, painted.widget)
        rect.moveCenter(option.rect.center())
        return rect

    def paint(self, painter, option, index):
        painted = QStyleOptionViewItem(option)
        self.initStyleOption(painted, index)
        style = painted.widget.style() if painted.widget else QApplication.style()
        painted.features &= ~QStyleOptionViewItem.ViewItemFeature.HasCheckIndicator
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, painted, painter, painted.widget)
        painted.rect = self.indicator_rect(option, index)
        painted.state &= ~(
            QStyle.StateFlag.State_On | QStyle.StateFlag.State_Off | QStyle.StateFlag.State_NoChange
        )
        painted.state |= (
            QStyle.StateFlag.State_On
            if painted.checkState == Qt.CheckState.Checked
            else QStyle.StateFlag.State_Off
        )
        style.drawPrimitive(
            QStyle.PrimitiveElement.PE_IndicatorItemViewItemCheck, painted, painter, painted.widget
        )

    def editorEvent(self, event, model, option, index):  # noqa: N802
        flags = model.flags(index)
        if not flags & Qt.ItemFlag.ItemIsEnabled or not flags & Qt.ItemFlag.ItemIsUserCheckable:
            return False
        if event.type() in (
            QEvent.Type.MouseButtonPress,
            QEvent.Type.MouseButtonRelease,
            QEvent.Type.MouseButtonDblClick,
        ):
            if event.button() != Qt.MouseButton.LeftButton or not self.indicator_rect(option, index).contains(
                event.position().toPoint()
            ):
                return False
            if event.type() != QEvent.Type.MouseButtonRelease:
                return True
        elif event.type() == QEvent.Type.KeyPress:
            if event.key() not in (Qt.Key.Key_Space, Qt.Key.Key_Select):
                return False
        else:
            return False
        checked = index.data(Qt.ItemDataRole.CheckStateRole) == Qt.CheckState.Checked
        return model.setData(
            index,
            Qt.CheckState.Unchecked if checked else Qt.CheckState.Checked,
            Qt.ItemDataRole.CheckStateRole,
        )


class CalibrationIndicatorDelegate(QStyledItemDelegate):
    """Keep the status color and shape legible even on selected rows."""

    def paint(self, painter, option, index):
        painted = QStyleOptionViewItem(option)
        self.initStyleOption(painted, index)
        symbol = painted.text
        painted.text = ""
        style = painted.widget.style() if painted.widget else QApplication.style()
        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, painted, painter, painted.widget)
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        size = min(option.rect.height() * 0.4, option.fontMetrics.height() * 0.8)
        center = option.rect.center()
        painter.translate(center)
        painter.setPen(
            QPen(
                index.data(Qt.ItemDataRole.ForegroundRole),
                max(1.5, size / 6),
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
        )
        if symbol == "✓":
            painter.drawLine(QPointF(-size / 2, 0), QPointF(-size / 8, size / 3))
            painter.drawLine(QPointF(-size / 8, size / 3), QPointF(size / 2, -size / 3))
        elif symbol == "A":
            # Vector A remains crisp at every interface scale and needs no glyph font.
            painter.drawLine(QPointF(-size / 2, size / 2), QPointF(0, -size / 2))
            painter.drawLine(QPointF(0, -size / 2), QPointF(size / 2, size / 2))
            painter.drawLine(QPointF(-size / 4, 0), QPointF(size / 4, 0))
        elif symbol == "✕":
            painter.drawLine(QPointF(-size / 3, -size / 3), QPointF(size / 3, size / 3))
            painter.drawLine(QPointF(-size / 3, size / 3), QPointF(size / 3, -size / 3))
        else:
            pen = painter.pen()
            pen.setWidthF(max(2.0, pen.widthF()))
            painter.setPen(pen)
            painter.drawLine(QPointF(-size / 3, 0), QPointF(size / 3, 0))
        painter.restore()


class TrialTableModel(QAbstractTableModel):
    inclusionChanged = Signal(tuple)

    CALIBRATION_SYMBOLS = {
        "automatic": ("A", COLORS["blue"]),
        "confirmed": ("✓", "#15803D"),
        "rejected": ("✕", COLORS["red"]),
        "pending": ("–", COLORS["orange"]),
    }
    DEFAULT_CALIBRATION = (
        False,
        "Automatic calibration selected; no current calibration acceptance has been verified.",
        "automatic",
    )

    COLUMNS = (
        "Use",
        "Calibration",
        "Trial",
        "Series",
        "Direction",
        "Duration",
        "Sampling",
        "Nodes",
        "QC",
        "Evidence",
    )

    def __init__(self, trials: Sequence[TrialRecord] = (), parent=None) -> None:
        super().__init__(parent)
        self._trials = tuple(trials)
        self._included = {trial.trial_id for trial in self._trials if trial.included}
        self._calibration = {}

    def rowCount(self, parent=QModelIndex()) -> int:  # noqa: B008, N802 - Qt API
        return 0 if parent.isValid() else len(self._trials)

    def columnCount(self, parent=QModelIndex()) -> int:  # noqa: B008, N802 - Qt API
        return 0 if parent.isValid() else len(self.COLUMNS)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):  # noqa: N802
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            return self.COLUMNS[section]
        return None

    def data(self, index: QModelIndex, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        trial = self._trials[index.row()]
        column = index.column()
        calibration = self._calibration.get(trial.trial_id, self.DEFAULT_CALIBRATION)
        if role == Qt.ItemDataRole.CheckStateRole and column == 0:
            return Qt.CheckState.Checked if trial.trial_id in self._included else Qt.CheckState.Unchecked
        if role == Qt.ItemDataRole.DisplayRole:
            values = (
                "",
                self.CALIBRATION_SYMBOLS[calibration[2]][0],
                trial.trial_id,
                trial.series,
                trial.direction,
                f"{trial.duration_s:.2f} s",
                f"{trial.sampling_hz:.3f} Hz",
                str(trial.sensor_count),
                trial.qc_status,
                trial.evidence_note,
            )
            return values[column]
        if role == Qt.ItemDataRole.ForegroundRole:
            if column == 1:
                return QColor(self.CALIBRATION_SYMBOLS[calibration[2]][1])
            if column == 8 and trial.qc_status.lower() not in {"pass", "valid"}:
                return QColor(COLORS["orange"])
            if column == 9:
                return QColor(COLORS["muted"])
        if role == Qt.ItemDataRole.TextAlignmentRole and column in {0, 1, 5, 6, 7}:
            return Qt.AlignmentFlag.AlignCenter
        if column == 1 and role == Qt.ItemDataRole.AccessibleTextRole:
            return f"Calibration: {calibration[2]}. {calibration[1]}"
        if role == Qt.ItemDataRole.ToolTipRole:
            if column == 1:
                return calibration[1]
            return str(trial.source_path) if trial.source_path else trial.evidence_note
        return None

    def flags(self, index: QModelIndex):
        flags = super().flags(index)
        if index.isValid() and index.column() == 0:
            flags |= Qt.ItemFlag.ItemIsUserCheckable
        return flags

    def setData(self, index: QModelIndex, value, role=Qt.ItemDataRole.EditRole):  # noqa: N802
        if not index.isValid() or index.column() != 0 or role != Qt.ItemDataRole.CheckStateRole:
            return False
        trial_id = self._trials[index.row()].trial_id
        if value == Qt.CheckState.Checked.value or value == Qt.CheckState.Checked:
            self._included.add(trial_id)
        else:
            self._included.discard(trial_id)
        self.dataChanged.emit(index, index, (Qt.ItemDataRole.CheckStateRole,))
        self.inclusionChanged.emit(self.included_trial_ids())
        return True

    def trial_at(self, row: int) -> TrialRecord | None:
        return self._trials[row] if 0 <= row < len(self._trials) else None

    def set_calibration_status(self, statuses):
        if statuses == self._calibration:
            return
        self._calibration = dict(statuses)
        if self._trials:
            self.dataChanged.emit(self.index(0, 1), self.index(len(self._trials) - 1, 1))

    def included_trial_ids(self) -> tuple[str, ...]:
        return tuple(trial.trial_id for trial in self._trials if trial.trial_id in self._included)

    def set_all_included(self, included: bool) -> None:
        self._included = {trial.trial_id for trial in self._trials} if included else set()
        if self._trials:
            self.dataChanged.emit(
                self.index(0, 0), self.index(len(self._trials) - 1, 0), (Qt.ItemDataRole.CheckStateRole,)
            )
        self.inclusionChanged.emit(self.included_trial_ids())


class RunTableModel(QAbstractTableModel):
    COLUMNS = ("Run", "Completed", "Algorithm", "Mode", "Evidence", "Trials", "Frame")

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.run_names = None
        self._runs: tuple[RunResult, ...] = ()

    def set_runs(self, runs: Sequence[RunResult]) -> None:
        self.beginResetModel()
        self._runs = tuple(reversed(tuple(runs)))
        self.endResetModel()

    def rowCount(self, parent=QModelIndex()) -> int:  # noqa: B008, N802 - Qt API
        return 0 if parent.isValid() else len(self._runs)

    def columnCount(self, parent=QModelIndex()) -> int:  # noqa: B008, N802 - Qt API
        return 0 if parent.isValid() else len(self.COLUMNS)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):  # noqa: N802
        if role == Qt.ItemDataRole.DisplayRole and orientation == Qt.Orientation.Horizontal:
            return self.COLUMNS[section]
        return None

    def data(self, index: QModelIndex, role=Qt.ItemDataRole.DisplayRole):
        if not index.isValid():
            return None
        result = self._runs[index.row()]
        if role == Qt.ItemDataRole.DisplayRole:
            values = (
                self.run_names.label(result.run_id) if self.run_names else result.run_id,
                result.completed_at.astimezone().strftime("%Y-%m-%d %H:%M:%S"),
                f"{result.algorithm_name} · {result.algorithm_version}",
                result.mode.value,
                result.evidence_tier.display_name,
                str(result.metrics.get("selected_trial_count", "—") if hasattr(result, "metrics")
                    else result.selected_trial_count),
                result.frame,
            )
            return values[index.column()]
        if role == Qt.ItemDataRole.ForegroundRole and index.column() == 4:
            return QColor(COLORS["orange"])
        if role == Qt.ItemDataRole.ToolTipRole:
            return "\n".join((result.run_id, *result.warnings))
        return None

    def result_at(self, row: int) -> RunResult | None:
        return self._runs[row] if 0 <= row < len(self._runs) else None
