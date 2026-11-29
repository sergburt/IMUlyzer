"""Session-persisted figure styles, with editable named profile copies."""

import json
from copy import deepcopy

from PySide6.QtCore import QSignalBlocker, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from cervical_imu_lab.services.analysis_styles import builtin_styles, editable_profile, encode


class AnalysisStyleSelector(QWidget):
    changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.profiles = builtin_styles()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.addWidget(QLabel("Style"))
        self.combo = QComboBox()
        self.combo.setObjectName("analysisFigureStyle")
        self.combo.setProperty("sessionTransient", True)
        self.combo.addItems(list(self.profiles))
        layout.addWidget(self.combo)
        self.edit_button = QPushButton("Edit / save style…")
        layout.addWidget(self.edit_button)
        self.combo.setToolTip(
            "Applies to all Analysis and Supplementary artwork.\n"
            "Style 3: title-free, 180 mm, 8/9 pt Arial, 300 dpi PNG and RGB TIFF.\n"
            "Export all renders approved manuscript Figures 2–10 as TIFF, PNG and vector PDF.\n"
            "Generate figures to apply; no Processing or Methods rerun."
        )
        self.combo.currentIndexChanged.connect(self.changed)
        self.edit_button.clicked.connect(self.edit)

    def encoded(self):
        return encode(self.profiles[self.combo.currentText()])

    def capture(self):
        return {"selected": self.combo.currentText(), "profiles": deepcopy(self.profiles)}

    def restore(self, state):
        profiles = deepcopy((state or {}).get("profiles", builtin_styles()))
        selected = (state or {}).get("selected", "Style 1")
        if not isinstance(profiles, dict) or selected not in profiles:
            raise ValueError("Invalid saved figure styles")
        # Old sessions default to Style 1; built-ins remain immutable anchors.
        if profiles.get("Style 1") is not None or "Style 2" not in profiles:
            raise ValueError("Saved styles must retain Style 1 and Style 2")
        for name, profile in profiles.items():
            encode(profile)
            if profile is not None and profile["name"] != name:
                raise ValueError("Style name does not match saved profile")
        # Built-in styles follow application revisions; named custom profiles
        # retain their saved sizes and wording. Never rewrite exported artwork.
        profiles = {**profiles, **builtin_styles()}
        self.profiles = profiles
        with QSignalBlocker(self.combo):
            self.combo.clear()
            self.combo.addItems(list(profiles))
            self.combo.setCurrentText(selected)

    def save_profile(self, profile):
        profile = json.loads(encode(profile))
        name = profile["name"]
        if name in builtin_styles():
            raise ValueError("Save a custom name to keep the built-in styles unchanged")
        self.profiles[name] = profile
        with QSignalBlocker(self.combo):
            if self.combo.findText(name) < 0:
                self.combo.addItem(name)
            self.combo.setCurrentText(name)
        self.changed.emit()

    def edit(self):
        dialog = QDialog(self)
        dialog.setWindowTitle("Save figure style")
        dialog.resize(780, 700)
        layout = QVBoxLayout(dialog)
        layout.addWidget(
            QLabel(
                "Fonts, sizes, colours, spacing, line/marker scales and figure text.\n"
                "Figure keys are export IDs (e.g. comparison_angle_phase, S1).\n"
                "Style 3 sizes are final printed points at article_width_mm (180 mm).\n"
                "Text edits do not change data or metric definitions. Save session to retain styles."
            )
        )
        profile = deepcopy(self.profiles[self.combo.currentText()] or editable_profile())
        name = QLineEdit(
            profile["name"] if profile["name"] not in builtin_styles() else profile["name"] + " custom"
        )
        layout.addWidget(name)
        editor = QPlainTextEdit(json.dumps(profile, ensure_ascii=False, indent=2))
        layout.addWidget(editor)
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        layout.addWidget(buttons)

        def save():
            try:
                edited = json.loads(editor.toPlainText())
                edited["name"] = name.text().strip()
                if edited["name"] in self.profiles and edited["name"] not in builtin_styles():
                    if (
                        QMessageBox.question(dialog, "Replace style?", f"Replace {edited['name']}?")
                        != QMessageBox.StandardButton.Yes
                    ):
                        return
                self.save_profile(edited)
            except (ValueError, TypeError, KeyError) as exc:
                QMessageBox.warning(dialog, "Invalid style", str(exc))
                return
            dialog.accept()

        buttons.accepted.connect(save)
        buttons.rejected.connect(dialog.reject)
        dialog.exec()
