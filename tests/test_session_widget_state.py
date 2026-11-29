from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from cervical_imu_lab.ui.session_widget_state import capture_controls, restore_controls


def test_blocked_restore_keeps_tab_heading_and_visible_page_together(qtbot):
    tabs = QTabWidget()
    qtbot.addWidget(tabs)
    first, second = QWidget(), QWidget()
    tabs.addTab(first, "First")
    tabs.addTab(second, "Second")
    tabs.setCurrentIndex(1)
    state = capture_controls(tabs)
    tabs.setCurrentIndex(0)
    events = []
    tabs.currentChanged.connect(events.append)
    assert restore_controls(tabs, state) == []
    assert tabs.currentIndex() == 1
    assert tabs.currentWidget() is second
    assert events == []


def form(qtbot):
    root = QWidget()
    qtbot.addWidget(root)
    layout = QVBoxLayout(root)
    root.number = QDoubleSpinBox()
    root.choice = QComboBox()
    root.choice.addItem("A", "a")
    root.choice.addItem("B", "b")
    root.check = QCheckBox("Checkbox")
    root.results = QTableWidget(1, 1)
    root.results.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    root.results.setItem(0, 0, QTableWidgetItem("Not evaluated"))
    for widget in (root.number, root.choice, root.check, root.results):
        layout.addWidget(widget)
    return root


def test_roundtrip_stable_attributes_without_signals(qtbot):
    old = form(qtbot)
    old.number.setValue(51.25)
    old.choice.setCurrentIndex(1)
    old.check.setChecked(True)
    state = capture_controls(old)
    assert "number" in state and "choice" in state
    new = form(qtbot)
    events = []
    new.number.valueChanged.connect(events.append)
    new.choice.currentIndexChanged.connect(events.append)
    new.check.toggled.connect(events.append)
    assert restore_controls(new, state) == []
    assert new.number.value() == 51.25
    assert new.choice.currentData() == "b"
    assert new.check.isChecked()
    assert events == []


def test_computed_scientific_status_cannot_be_restored_as_pass(qtbot):
    root = form(qtbot)
    root.results.item(0, 0).setText("PASS")
    assert capture_controls(root)["results"]["cells"] == []
    root.results.item(0, 0).setText("Not evaluated")
    restore_controls(root, {"results": {"kind": "table", "cells": [[0, 0, "PASS", 0]]}})
    assert root.results.item(0, 0).text() == "Not evaluated"


def test_unknown_choice_warns_and_never_selects_arbitrary_algorithm(qtbot):
    root = form(qtbot)
    warnings = restore_controls(root, {"choice": {"kind": "combo", "data": "missing",
                                                 "text": "Missing", "index": 1}})
    assert warnings and root.choice.currentData() == "a"


def test_exact_late_choice_cannot_match_equal_label_with_different_source(qtbot):
    root = form(qtbot)
    root.choice.clear()
    root.choice.addItem("Shared cohort snapshot · N=2", ("new-1", "new-2"))
    events = []
    root.choice.currentIndexChanged.connect(events.append)
    warnings = restore_controls(root, {"choice": {
        "kind": "combo", "data": ["saved-1", "saved-2"],
        "text": "Shared cohort snapshot · N=2", "index": 0,
    }}, clear_unavailable_choices=True, exact_combo_data=True)
    assert warnings and root.choice.currentIndex() == -1
    assert events == []


def test_transient_session_toolbar_not_saved(qtbot):
    root = form(qtbot)
    root.toolbar = QWidget(root)
    root.toolbar.setProperty("sessionTransient", True)
    root.toolbar.toggle = QCheckBox("not persisted", root.toolbar)
    root.toolbar.toggle.setChecked(True)
    assert not any("toolbar" in key for key in capture_controls(root))


def test_checkable_algorithm_items_roundtrip(qtbot):
    root = form(qtbot)
    item = root.choice.model().item(0)
    item.setCheckable(True)
    item.setCheckState(Qt.CheckState.Checked)
    state = capture_controls(root)
    item.setCheckState(Qt.CheckState.Unchecked)
    restore_controls(root, state)
    assert item.checkState() == Qt.CheckState.Checked


def test_unshown_splitters_do_not_save_collapsed_layout(qtbot):
    root = QWidget()
    qtbot.addWidget(root)
    root.splitter = QSplitter(root)
    root.splitter.addWidget(QWidget())
    root.splitter.addWidget(QWidget())
    assert "splitter" not in capture_controls(root)


def test_saved_splitter_proportions_wait_until_tab_is_shown(qtbot):
    from cervical_imu_lab.ui.session_widget_state import restore_visible_splitters
    root = QWidget()
    qtbot.addWidget(root)
    root.resize(700, 400)
    layout = QVBoxLayout(root)
    root.splitter = QSplitter()
    root.splitter.addWidget(QWidget())
    root.splitter.addWidget(QWidget())
    layout.addWidget(root.splitter)
    state = {"splitter": {"kind": "splitter", "sizes": [200, 400], "laid_out": True}}
    restore_controls(root, state)
    assert capture_controls(root)["splitter"]["sizes"] == [200, 400]
    root.show()
    restore_visible_splitters(root)
    sizes = root.splitter.sizes()
    assert sizes[0] > 0 and sizes[1] > 0
    assert abs(sizes[0] / sum(sizes) - 1 / 3) < 0.02


def test_blocking_dynamic_children_is_safe_when_model_replaces_them(qtbot):
    from shiboken6 import delete

    from cervical_imu_lab.ui.session_widget_state import blocked_tree
    root = form(qtbot)
    with blocked_tree(root):
        delete(root.check)
    assert not root.signalsBlocked()
