"""Aspect-preserving raster display without Matplotlib or source hydration."""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QLabel, QSizePolicy


class SavedFigurePreview(QLabel):
    def __init__(self, pixmap, parent=None):
        super().__init__(parent)
        self._original = pixmap
        self.setMinimumSize(1, 1)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)

    def resizeEvent(self, event):  # noqa: N802
        super().resizeEvent(event)
        self.setPixmap(self._original.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                            Qt.TransformationMode.SmoothTransformation))
