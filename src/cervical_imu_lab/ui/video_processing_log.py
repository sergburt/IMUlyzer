"""Live, read-only view of persistent tracking timing records."""

from pathlib import Path
from PySide6.QtCore import QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QComboBox, QDialog, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QVBoxLayout
from cervical_imu_lab.video.processing_log import log_root, report


def install(tab, layout):
    button = QPushButton("Processing log…")
    button.setToolTip("Live stage/pass timings, including failed and cancelled attempts. Logs persist after closing the app.")
    button.clicked.connect(lambda: show(tab))
    tab.processing_log_button = button
    layout.addWidget(button)


def show(tab):
    existing = getattr(tab, "_processing_log_dialog", None)
    if existing is not None:
        existing.show()
        existing.raise_()
        return
    dialog = QDialog(tab)
    dialog.setWindowTitle("Video processing log")
    dialog.resize(950, 600)
    layout = QVBoxLayout(dialog)
    selector = QComboBox()
    selector.setMinimumContentsLength(35)
    row = QHBoxLayout()
    row.addWidget(selector, 1)
    folder = QPushButton("Open log folder")
    folder.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(
        str(selector.currentData() or log_root()))))
    row.addWidget(folder)
    layout.addLayout(row)
    layout.addWidget(QLabel("Auto-refresh every 2 seconds. Timings are diagnostic, not scientific measurements."))
    text = QPlainTextEdit()
    text.setReadOnly(True)
    layout.addWidget(text)

    def refresh():
        try:
            directories = sorted((p for p in log_root().iterdir() if p.is_dir()), reverse=True)[:100]
        except OSError:
            directories = []
        selected = selector.currentData()
        names = [str(p) for p in directories]
        if [selector.itemData(i) for i in range(selector.count())] != names:
            selector.blockSignals(True)
            selector.clear()
            for path in directories:
                selector.addItem(path.name, str(path))
            index = selector.findData(selected)
            selector.setCurrentIndex(max(0, index))
            selector.blockSignals(False)
        content = report(Path(selector.currentData())) if selector.currentData() else "No processing logs yet. Logs start with the next tracking run."
        if content != text.toPlainText():
            bar = text.verticalScrollBar()
            position, at_end = bar.value(), bar.value() == bar.maximum()
            text.setPlainText(content)
            bar.setValue(bar.maximum() if at_end else position)

    timer = QTimer(dialog)
    timer.setInterval(2000)
    timer.timeout.connect(refresh)
    selector.currentIndexChanged.connect(refresh)
    dialog.finished.connect(timer.stop)
    dialog.finished.connect(lambda _: setattr(tab, "_processing_log_dialog", None))
    dialog.finished.connect(dialog.deleteLater)
    tab._processing_log_dialog = dialog
    refresh()
    timer.start()
    dialog.show()
