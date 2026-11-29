"""Declarative, signal-blocked persistence for user-editable Qt controls.

Scientific objects are persisted by domain serializers, never by pickling a
widget. Semantic Python attribute paths take precedence over structural paths.
Computed labels, enabled states and running processes are deliberately absent.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from contextlib import contextmanager

from PySide6.QtCore import QObject, Qt
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractItemView,
    QComboBox,
    QDoubleSpinBox,
    QGroupBox,
    QLineEdit,
    QListWidget,
    QPlainTextEdit,
    QSlider,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QWidget,
)
from shiboken6 import isValid


def _plain(value):
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError):
        return None


def _supported(widget):
    return isinstance(
        widget,
        (
            QAbstractButton,
            QComboBox,
            QSpinBox,
            QDoubleSpinBox,
            QSlider,
            QLineEdit,
            QPlainTextEdit,
            QTextEdit,
            QSplitter,
            QTabWidget,
            QTableWidget,
            QListWidget,
            QGroupBox,
        ),
    )


def control_inventory(root: QWidget) -> dict[str, QWidget]:
    """Stable keys and a discoverable inventory, including nested form dictionaries."""
    widgets = [root, *root.findChildren(QWidget)]
    owned = {id(widget): widget for widget in widgets}
    names: dict[int, str] = {}
    visited: set[int] = set()

    def attributes(owner, prefix, depth=0):
        if id(owner) in visited or depth > 8:
            return
        visited.add(id(owner))
        for name, value in sorted(vars(owner).items()):
            if name.startswith("_session"):
                continue
            key = f"{prefix}.{name}" if prefix else name
            values = (
                value.items()
                if isinstance(value, Mapping)
                else (enumerate(value) if isinstance(value, (list, tuple)) else [(None, value)])
            )
            for child_key, child in values:
                child_path = key if child_key is None else f"{key}[{child_key}]"
                if isinstance(child, QWidget) and id(child) in owned:
                    names.setdefault(id(child), child_path)
                    attributes(child, child_path, depth + 1)
                elif isinstance(child, Mapping):
                    for inner_key, inner in child.items():
                        if isinstance(inner, QWidget) and id(inner) in owned:
                            path = f"{child_path}[{inner_key}]"
                            names.setdefault(id(inner), path)
                            attributes(inner, path, depth + 1)

    attributes(root, "")

    def structural(widget):
        parts = []
        cursor = widget
        while cursor is not root and cursor is not None:
            parent = cursor.parent()
            if parent is None:
                break
            label = cursor.objectName()
            if not label:
                peers = [child for child in parent.children() if type(child) is type(cursor)]
                label = f"{type(cursor).__name__}:{peers.index(cursor)}"
            parts.append(label)
            cursor = parent
        return "@/" + "/".join(reversed(parts))

    output = {}
    for widget in widgets:
        if not _supported(widget):
            continue
        cursor = widget
        excluded = False
        while cursor is not None and cursor is not root:
            if type(cursor).__module__.startswith("pyqtgraph") or cursor.property("sessionTransient"):
                excluded = True
                break
            cursor = cursor.parent()
        # A spin box/combo owns an internal QLineEdit; only persist the owner.
        if isinstance(widget, QLineEdit) and isinstance(
            widget.parent(), (QComboBox, QSpinBox, QDoubleSpinBox)
        ):
            continue
        if excluded:
            continue
        key = names.get(id(widget), structural(widget))
        if key in output:
            key = structural(widget)
        output[key] = widget
    return output


@contextmanager
def blocked_tree(root: QObject):
    # Dynamic combo/list models may destroy child QObjects while restoring.
    # A QSignalBlocker's destructor dereferences its original object, even if
    # C++ already deleted it. Track wrappers and validate them before restoring.
    states = [(item, item.blockSignals(True)) for item in [root, *root.findChildren(QObject)]
              if isValid(item)]
    try:
        yield
    finally:
        # QTabWidget updates its page stack through an internal tab-bar
        # signal. Blocking the entire tree suppresses that connection too:
        # the heading can say "Timing" while the first page remains open.
        # Reconcile the stack before releasing signals, without activating
        # application callbacks or numerical work during restoration.
        for item, _ in states:
            if isValid(item) and isinstance(item, QTabWidget) and item.currentIndex() >= 0:
                stack = item.findChild(QStackedWidget, "qt_tabwidget_stackedwidget")
                page = item.widget(item.currentIndex())
                if stack is not None and stack.currentWidget() is not page:
                    stack.setCurrentWidget(page)
        for item, previous in reversed(states):
            if isValid(item):
                item.blockSignals(previous)


def capture_controls(root: QWidget) -> dict:
    state = {}
    for key, widget in control_inventory(root).items():
        value = None
        if isinstance(widget, QComboBox):
            value = {
                "kind": "combo",
                "data": _plain(widget.currentData()),
                "text": widget.currentText(),
                "index": widget.currentIndex(),
            }
            model = widget.model()
            checked = []
            for index in range(widget.count()):
                item = model.item(index) if hasattr(model, "item") else None
                if item is not None and item.isCheckable():
                    checked.append(
                        {
                            "text": item.text(),
                            "data": _plain(item.data(Qt.ItemDataRole.UserRole)),
                            "checked": item.checkState() == Qt.CheckState.Checked,
                        }
                    )
            if checked:
                value["checked"] = checked
        elif isinstance(widget, (QSpinBox, QDoubleSpinBox, QSlider)):
            value = {"kind": "value", "value": widget.value()}
        elif isinstance(widget, QAbstractButton) and widget.isCheckable():
            value = {"kind": "checked", "value": widget.isChecked()}
        elif isinstance(widget, QGroupBox) and widget.isCheckable():
            value = {"kind": "checked", "value": widget.isChecked()}
        elif isinstance(widget, QLineEdit) and not widget.isReadOnly():
            if widget.echoMode() == QLineEdit.EchoMode.Normal:
                value = {"kind": "text", "value": widget.text()}
        elif isinstance(widget, (QPlainTextEdit, QTextEdit)) and not widget.isReadOnly():
            value = {"kind": "plain_text", "value": widget.toPlainText()}
        elif isinstance(widget, QSplitter):
            # A never-shown tab has not received its final layout. Saving its
            # provisional [width, 0, 0] would collapse plots on first reopen.
            pending = widget.property("sessionSavedSizes")
            sizes = list(pending) if pending else widget.sizes()
            if sum(sizes) > 0 and (pending or widget.isVisible() or root.property("sessionLayoutReady")):
                value = {"kind": "splitter", "sizes": sizes, "laid_out": True}
        elif isinstance(widget, QTabWidget):
            value = {
                "kind": "tab",
                "text": widget.tabText(widget.currentIndex()),
                "index": widget.currentIndex(),
            }
        elif isinstance(widget, QListWidget):
            value = {
                "kind": "list",
                "current": widget.currentRow(),
                "selected": [index for index in range(widget.count()) if widget.item(index).isSelected()],
                "checked": [
                    [index, widget.item(index).checkState().value]
                    for index in range(widget.count())
                    if widget.item(index).flags() & Qt.ItemFlag.ItemIsUserCheckable
                ],
            }
        elif isinstance(widget, QTableWidget):
            cells = []
            for row in range(widget.rowCount()):
                for column in range(widget.columnCount()):
                    item = widget.item(row, column)
                    if (
                        widget.editTriggers() != QAbstractItemView.EditTrigger.NoEditTriggers
                        and item is not None
                        and item.flags() & Qt.ItemFlag.ItemIsEditable
                    ):
                        cells.append([row, column, item.text(), item.checkState().value])
            value = {
                "kind": "table",
                "cells": cells,
                "row": widget.currentRow(),
                "column": widget.currentColumn(),
            }
        if value is not None:
            state[key] = value
    return state


def restore_controls(root: QWidget, state: Mapping, *, clear_unavailable_choices=False,
                     exact_combo_data=False) -> list[str]:
    warnings = []
    migrate = getattr(root, "migrate_control_state", None)
    if callable(migrate):
        state = migrate(state)
    controls = control_inventory(root)
    with blocked_tree(root):
        for key, value in state.items():
            widget = controls.get(key)
            if widget is None:
                warnings.append(f"Saved control is unavailable: {key}")
                continue
            try:
                restore_custom = getattr(widget, "restore_control_state", None)
                if callable(restore_custom):
                    restore_custom(value)
                    continue
                kind = value["kind"]
                if kind == "combo" and isinstance(widget, QComboBox):
                    selected = -1
                    if value.get("data") is not None:
                        selected = next(
                            (i for i in range(widget.count()) if _plain(widget.itemData(i)) == value["data"]),
                            -1,
                        )
                    allow_label = not exact_combo_data or value.get("data") is None
                    if selected < 0 and allow_label:
                        selected = widget.findText(value.get("text", ""))
                    if selected < 0 and allow_label:
                        # Parameter labels can change while their saved canonical values do not.
                        selected = widget.findData(value.get("text", ""))
                    if selected >= 0:
                        widget.setCurrentIndex(selected)
                    elif widget.isEditable():
                        widget.setEditText(value.get("text", ""))
                    elif value.get("index", -1) >= 0:
                        if clear_unavailable_choices:
                            widget.setCurrentIndex(-1)
                        warnings.append(f"Saved choice is unavailable: {key}: {value.get('text')}")
                    for entry in value.get("checked", []):
                        for index in range(widget.count()):
                            item = widget.model().item(index) if hasattr(widget.model(), "item") else None
                            if item is not None and item.text() == entry["text"]:
                                item.setCheckState(
                                    Qt.CheckState.Checked if entry["checked"] else Qt.CheckState.Unchecked
                                )
                    if hasattr(widget, "_update_summary"):
                        widget._update_summary()
                elif kind == "value" and isinstance(widget, (QSpinBox, QDoubleSpinBox, QSlider)):
                    widget.setValue(value["value"])
                elif kind == "checked" and hasattr(widget, "setChecked"):
                    from .style import CollapsibleCard

                    card = widget.parentWidget()
                    if isinstance(card, CollapsibleCard) and widget is card.toggle_button:
                        # Signals are deliberately blocked during restoration;
                        # restore the owning panel, not just its button checkmark.
                        card.set_collapsed(bool(value["value"]))
                    else:
                        widget.setChecked(bool(value["value"]))
                elif kind == "text" and isinstance(widget, QLineEdit):
                    widget.setText(str(value["value"]))
                elif kind == "plain_text" and isinstance(widget, (QPlainTextEdit, QTextEdit)):
                    widget.setPlainText(str(value["value"]))
                elif kind == "splitter" and isinstance(widget, QSplitter):
                    if value.get("laid_out") and sum(value["sizes"]) > 0:
                        if widget.isVisible():
                            widget.setSizes(value["sizes"])
                        else:
                            widget.setProperty("sessionSavedSizes", value["sizes"])
                elif kind == "tab" and isinstance(widget, QTabWidget):
                    index = next((i for i in range(widget.count()) if widget.tabText(i) == value["text"]), -1)
                    if index >= 0:
                        widget.setCurrentIndex(index)
                elif kind == "list" and isinstance(widget, QListWidget):
                    widget.setCurrentRow(min(value["current"], widget.count() - 1))
                    for index in value.get("selected", []):
                        if 0 <= index < widget.count():
                            widget.item(index).setSelected(True)
                    for index, checked in value.get("checked", []):
                        if 0 <= index < widget.count():
                            widget.item(index).setCheckState(Qt.CheckState(checked))
                elif kind == "table" and isinstance(widget, QTableWidget):
                    cells = (
                        value.get("cells", [])
                        if (widget.editTriggers() != QAbstractItemView.EditTrigger.NoEditTriggers)
                        else []
                    )
                    for row, column, text, checked in cells:
                        if 0 <= row < widget.rowCount() and 0 <= column < widget.columnCount():
                            item = widget.item(row, column)
                            if item is None:
                                item = QTableWidgetItem()
                                widget.setItem(row, column, item)
                            item.setText(text)
                            item.setCheckState(Qt.CheckState(checked))
                    widget.setCurrentCell(value.get("row", -1), value.get("column", -1))
            except (TypeError, ValueError, RuntimeError, KeyError) as exc:
                warnings.append(f"Cannot restore {key}: {exc}")
    return warnings


def restore_visible_splitters(root: QWidget) -> None:
    """Apply saved proportions only after the tab has a real layout geometry."""
    for widget in root.findChildren(QSplitter):
        pending = widget.property("sessionSavedSizes")
        if pending and sum(pending) > 0:
            widget.setSizes(list(pending))
            widget.setProperty("sessionSavedSizes", None)
    root.setProperty("sessionLayoutReady", True)
