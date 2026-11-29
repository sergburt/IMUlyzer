"""Compact run names are presentation aliases, never replacements for evidence IDs."""

from __future__ import annotations

import re
from datetime import date

from PySide6.QtCore import QSignalBlocker, QSize, Qt, QTimer, Signal
from PySide6.QtWidgets import QComboBox, QSizePolicy

_NAME = re.compile(r"^RUN-(\d{8})-([1-9]\d*)$")


class RunNames:
    def __init__(self):
        self.names = {}

    def label(self, identity):
        identity = str(identity)
        if identity not in self.names:
            stamp = re.search(r"(?:RUN-?)(\d{8})", identity)
            day = stamp[1] if stamp else date.today().strftime("%Y%m%d")
            numbers = [
                int(match[2])
                for label in self.names.values()
                if (match := _NAME.fullmatch(label)) and match[1] == day
            ]
            self.names[identity] = f"RUN-{day}-{max(numbers, default=0) + 1}"
        return self.names[identity]

    @staticmethod
    def validate(payload):
        if (
            not isinstance(payload, dict)
            or any(
                not isinstance(key, str)
                or not key
                or not isinstance(value, str)
                or not _NAME.fullmatch(value)
                for key, value in payload.items()
            )
            or len(set(payload.values())) != len(payload)
        ):
            raise ValueError("Invalid or duplicate saved run display aliases")

    def restore(self, payload):
        self.validate(payload)
        # Older Processing A/B selectors accidentally named child trajectories
        # as RUNs. These are display aliases only, never stored result identities.
        self.names = {key: value for key, value in payload.items() if not key.startswith("branch:")}


def run_key(value):
    if isinstance(value, dict):
        if value.get("kind") == "capstone":
            return None
        if value.get("kind") == "comparison":
            return f"{value['id']}@science:{value['sha256']}"
        return value.get("id")
    if isinstance(value, str) and value and not value.startswith(("__", "branch:")):
        if re.fullmatch(r"[a-f0-9]{64}", value):
            return f"execution:{value}"
        if re.fullmatch(r"IMUCMP-.*@[a-f0-9]{64}", value):
            return f"execution:{value.rsplit('@', 1)[1]}"
        return value
    return None


class RunSelector(QComboBox):
    """Same compact component for typed, single-source, sweep and A/B selection."""

    IdentityRole = Qt.ItemDataRole.UserRole + 81

    def __init__(self, parent=None):
        super().__init__(parent)
        self.names = RunNames()
        self.setMinimumContentsLength(14)
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setAccessibleName("Run")

    def addItem(self, text, userData=None):  # noqa: N802
        identity = run_key(userData)
        self.add_run(text, identity, userData)

    def add_run(self, detail, identity, value):
        super().addItem(self.names.label(identity) if identity else detail, value)
        row = self.count() - 1
        self.setItemData(row, identity, self.IdentityRole)
        if identity:
            self.setItemData(row, f"{detail}\nExact identity: {identity}", Qt.ItemDataRole.ToolTipRole)

    def bind_names(self, names):
        self.names = names
        blocker = QSignalBlocker(self)
        for row in range(self.count()):
            identity = self.itemData(row, self.IdentityRole)
            if identity:
                self.setItemText(row, names.label(identity))
        del blocker


class RunSelectorProxy(QComboBox):
    """Mirror the active view's existing selector; do not own another source state."""

    runActivated = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("globalRunSelector")
        self.setProperty("sessionTransient", True)
        self.setMinimumWidth(0)
        self.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(1)
        self.setAccessibleName("Run for the active workspace")
        self.setPlaceholderText("Select a saved RUN…")
        self.setStyleSheet(
            "QComboBox#globalRunSelector { border-radius: 0px; padding: 0px 6px; min-height: 0px; }"
        )
        self.source = None
        self.row_filter = lambda _reference: True
        self.source_enabled = lambda source: source.isEnabled()
        self._connections = []
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.refresh)
        self.activated.connect(self._activate)

    def sizeHint(self):  # noqa: N802
        size = super().sizeHint()
        return QSize(
            getattr(self, "chrome_width", size.width()), getattr(self, "chrome_height", size.height())
        )

    def bind(self, source):
        if source is self.source:
            self.refresh()
            return
        for signal, callback in self._connections:
            signal.disconnect(callback)
        self._connections = []
        self.hidePopup()
        self.source = source
        if source is not None:
            for signal in (
                source.currentIndexChanged,
                source.model().rowsInserted,
                source.model().rowsRemoved,
                source.model().dataChanged,
                source.model().modelReset,
            ):

                def callback(*_args):
                    self._timer.start(0)

                signal.connect(callback)
                self._connections.append((signal, callback))
        self.refresh()

    def refresh(self):
        source = self.source
        if source is not None:
            rows = [row for row in range(source.count()) if self.row_filter(source.itemData(row))]
            # A filtered transient preview must not masquerade as the first RUN.
            selected = rows.index(source.currentIndex()) if source.currentIndex() in rows else -1
            unchanged = self.count() == len(rows) and all(
                self.itemText(index) == source.itemText(row)
                and self.itemData(index) == source.itemData(row)
                and self.itemData(index, Qt.ItemDataRole.ToolTipRole)
                == source.itemData(row, Qt.ItemDataRole.ToolTipRole)
                for index, row in enumerate(rows)
            )
            if unchanged and self.currentIndex() == selected:
                self.setEnabled(self.source_enabled(source))
                self.setToolTip(source.toolTip())
                return
            if self.view().isVisible():
                # Session/status refreshes must not clear an open popup under
                # the pointer. Apply changed inventory after it closes.
                self._timer.start(150)
                return
        blocker = QSignalBlocker(self)
        self.clear()
        source = self.source
        if source is not None:
            for row in rows:
                self.addItem(source.itemText(row), source.itemData(row))
                self.setItemData(
                    self.count() - 1,
                    source.itemData(row, Qt.ItemDataRole.ToolTipRole),
                    Qt.ItemDataRole.ToolTipRole,
                )
            self.setCurrentIndex(selected)
            self.setEnabled(self.source_enabled(source))
            self.setToolTip(source.toolTip())
        else:
            self.addItem("—", None)
            self.setEnabled(False)
            self.setToolTip("This view has no single run selection. A/B views retain their two selectors.")
        del blocker

    def _activate(self, index):
        if self.source is not None and not self.source_enabled(self.source):
            self.refresh()
            return
        if self.source is not None and 0 <= index < self.count():
            reference = self.itemData(index)
            match = next(
                (row for row in range(self.source.count()) if self.source.itemData(row) == reference), -1
            )
            if match < 0 or not self.row_filter(reference):
                self.hidePopup()
                self.refresh()
                return
            self.source.setCurrentIndex(match)
            self.refresh()
            self.runActivated.emit(reference)
