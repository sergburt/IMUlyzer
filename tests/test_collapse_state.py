"""Every shared expand control reflects actual state, including session restore."""

import pytest
from PySide6.QtWidgets import QVBoxLayout, QWidget
from test_session_controller import window  # noqa: F401

from cervical_imu_lab.ui.session_widget_state import capture_controls, restore_controls
from cervical_imu_lab.ui.style import CollapsibleCard


def check_state(card, collapsed):
    assert card.is_collapsed is collapsed
    assert card.content_widget.isHidden() is collapsed
    assert card.toggle_button.isChecked() is collapsed
    label = "Expand" if collapsed else "Collapse"
    assert card.toggle_button.text() == label
    assert card.toggle_button.toolTip().startswith(label)
    assert card.toggle_button.accessibleName().startswith(label)


@pytest.mark.parametrize("collapsed", [True, False])
def test_signal_blocked_restore_updates_panel_and_action(qtbot, collapsed):
    root = QWidget()
    qtbot.addWidget(root)
    root.card = CollapsibleCard("Settings")
    QVBoxLayout(root).addWidget(root.card)
    root.card.set_collapsed(collapsed)
    state = capture_controls(root)
    root.card.set_collapsed(not collapsed)
    events = []
    root.card.collapsedChanged.connect(events.append)
    assert restore_controls(root, state) == []
    assert events == []
    check_state(root.card, collapsed)
    root.card.toggle_button.click()
    check_state(root.card, not collapsed)


def test_all_app_cards_toggle_and_restore_consistently(window):  # noqa: F811
    cards = [card for card in window.findChildren(CollapsibleCard) if card._collapsible]
    assert len(cards) >= 5
    for card in cards:
        card.set_collapsed(True)
        check_state(card, True)
        card.toggle_button.click()
        check_state(card, False)
        state = capture_controls(card)
        card.set_collapsed(True)
        assert restore_controls(card, state) == []
        check_state(card, False)
        card.toggle_button.click()
        check_state(card, True)
