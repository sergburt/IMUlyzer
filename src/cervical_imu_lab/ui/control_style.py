"""Use one painted/hit-tested control style instead of mixed native/QSS controls."""

from PySide6.QtWidgets import QAbstractItemView, QAbstractSpinBox, QCheckBox, QStyleFactory


def apply_control_style(window, widgets):
    # Native Windows themed indicators can disagree with stylesheet geometry at
    # scaled sizes. Fusion supplies both drawing and hit testing for these controls.
    for widget in widgets:
        if isinstance(widget, (QAbstractSpinBox, QAbstractItemView, QCheckBox)) and not widget.property(
            "inputStyleInstalled"
        ):
            # Do not share QSS base instances: replacing one dynamic control can
            # release its proxy's base while other controls still reference it.
            widget._input_control_style = QStyleFactory.create("Fusion")
            widget._input_control_style.setParent(widget)
            widget.setStyle(widget._input_control_style)
            widget.setProperty("inputStyleInstalled", True)
