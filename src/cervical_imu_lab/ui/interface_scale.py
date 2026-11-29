"""Window-scoped UI density; never rescales graphics-scene/data coordinates."""

from __future__ import annotations

import re
from weakref import WeakKeyDictionary

from PySide6.QtCore import QEvent, QObject, QSettings, QSize, Qt, QTimer
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QFormLayout,
    QGridLayout,
    QHeaderView,
    QLayout,
    QSplitter,
    QTabWidget,
    QToolBar,
    QWidget,
)

SCALE_PRESETS = (130, 120, 110, 100, 90, 80, 70)
SETTINGS_KEY = "appearance/interface_scale_percent"
_DIMENSION = re.compile(r"(?<![\w#.-])(-?\d+(?:\.\d+)?)(px|pt)\b")
_UNLIMITED = 16777215


def read_scale(settings: QSettings) -> int:
    try:
        value = int(str(settings.value(SETTINGS_KEY, 100)))
    except (ValueError, TypeError):
        return 100
    return value if value in SCALE_PRESETS else 100


def scaled_stylesheet(source: str, factor: float) -> str:
    """Scale dimensional literals only, leaving colors, weights and selectors intact."""
    if factor == 1:
        return source
    return _DIMENSION.sub(lambda m: f"{float(m[1]) * factor:g}{m[2]}", source)


class InterfaceScaleController(QObject):
    """Scale QWidget presentation from original metrics, not from last zoom.

    Retains no tracking or export state. New child widgets and updated styles
    are handled after construction. Graphics items and plotting data are outside
    this controller; only their containing widget's layout may change.
    """

    def __init__(self, window: QWidget, settings: QSettings) -> None:
        super().__init__(window)
        self.window = window
        self.settings = settings
        self.percent = read_scale(settings)
        self._states: WeakKeyDictionary = WeakKeyDictionary()
        self._fonts: WeakKeyDictionary = WeakKeyDictionary()
        self._screen = None
        self._window_handle = None
        self._busy = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.apply)
        QApplication.instance().installEventFilter(self)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        if (
            not self._busy
            and not getattr(self.window, "_session_restoring", False)
            and isinstance(watched, QWidget)
            and event.type() in (QEvent.Type.Show, QEvent.Type.PolishRequest, QEvent.Type.StyleChange)
            and (watched is self.window or self.window.isAncestorOf(watched))
        ):
            self._timer.start(0)
        return False

    def set_percent(self, percent: int) -> None:
        if type(percent) is not int or percent not in SCALE_PRESETS:
            raise ValueError("unsupported interface scale")
        self.percent = percent
        self.settings.setValue(SETTINGS_KEY, percent)
        self.settings.sync()
        self.apply()
        self.fit_to_screen(initial=False)

    def _metric(self, obj, name, current, setter, transform) -> None:
        state = self._states.setdefault(obj, {})
        baseline, last = state.get(name, (current, current))
        # A caller may change its stylesheet/constraints after initial display.
        if current != last:
            baseline = current
        target = transform(baseline)
        state[name] = (baseline, target)
        if current != target:
            setter(target)

    def apply(self, *, force=False) -> None:
        if self._busy:
            return
        if not force and getattr(self.window, "_session_restoring", False):
            # Loading workers pump Qt. Repeated Polish/Show events must not
            # rescan every tab while controls and snapshots are being installed.
            # The load coordinator performs one final forced application.
            self._timer.stop()
            return
        self._busy = True
        self._timer.stop()
        try:
            factor = self.percent / 100

            def extent(value: int) -> int:
                return value if value < 0 or value >= _UNLIMITED else max(0, round(value * factor))

            def size(value: QSize) -> QSize:
                return QSize(extent(value.width()), extent(value.height()))

            widgets = [self.window, *self.window.findChildren(QWidget)]
            from .control_style import apply_control_style

            apply_control_style(self.window, widgets)
            previous_fonts = dict(self._fonts)
            # Stylesheet widgets do not consistently inherit later parent-font
            # changes. Capture all original fonts before changing any ancestor.
            for widget in widgets:
                if widget not in self._fonts:
                    baseline = QFont(widget.font())
                    parent = widget.parentWidget()
                    if (
                        parent in previous_fonts
                        and not widget.isWindow()
                        and not widget.testAttribute(Qt.WidgetAttribute.WA_SetFont)
                        and "font" not in widget.styleSheet()
                    ):
                        baseline = QFont(previous_fonts[parent])
                    self._fonts[widget] = baseline
            # Snapshot dimensions before font/style changes cause layout updates.
            for widget in widgets:
                if widget is not self.window and not widget.property("dynamicLayoutSize"):
                    self._metric(widget, "minimum", widget.minimumSize(), widget.setMinimumSize, size)
                if not widget.property("dynamicLayoutSize"):
                    self._metric(widget, "maximum", widget.maximumSize(), widget.setMaximumSize, size)
                if isinstance(widget, (QAbstractButton, QTabWidget, QToolBar)):
                    self._metric(widget, "icons", widget.iconSize(), widget.setIconSize, size)
                if isinstance(widget, QSplitter):
                    self._metric(widget, "handle", widget.handleWidth(), widget.setHandleWidth, extent)
                if isinstance(widget, QHeaderView):
                    self._metric(
                        widget, "section", widget.defaultSectionSize(), widget.setDefaultSectionSize, extent
                    )
                self._metric(
                    widget,
                    "stylesheet",
                    widget.styleSheet(),
                    widget.setStyleSheet,
                    lambda value: scaled_stylesheet(value, factor),
                )
            for layout in self.window.findChildren(QLayout):
                margins = layout.contentsMargins()
                self._metric(
                    layout,
                    "margins",
                    (margins.left(), margins.top(), margins.right(), margins.bottom()),
                    lambda value, layout=layout: layout.setContentsMargins(*value),
                    lambda value: tuple(extent(x) for x in value),
                )
                if isinstance(layout, (QGridLayout, QFormLayout)):
                    self._metric(
                        layout,
                        "horizontal_spacing",
                        layout.horizontalSpacing(),
                        layout.setHorizontalSpacing,
                        extent,
                    )
                    self._metric(
                        layout,
                        "vertical_spacing",
                        layout.verticalSpacing(),
                        layout.setVerticalSpacing,
                        extent,
                    )
                else:
                    self._metric(layout, "spacing", layout.spacing(), layout.setSpacing, extent)
            for widget in widgets:
                font = QFont(self._fonts[widget])
                if font.pointSizeF() > 0:
                    font.setPointSizeF(font.pointSizeF() * factor)
                elif font.pixelSize() > 0:
                    font.setPixelSize(max(1, round(font.pixelSize() * factor)))
                if widget.font() != font:
                    widget.setFont(font)
        finally:
            self._busy = False
        handle = self.window.windowHandle()
        if handle is not None and handle is not self._window_handle:
            self._window_handle = handle
            handle.screenChanged.connect(self._screen_changed)
            self._screen_changed(handle.screen())
        self.fit_to_screen(initial=False)

    def _screen_changed(self, screen) -> None:
        if self._screen is not None:
            try:
                self._screen.availableGeometryChanged.disconnect(self._available_changed)
            except (RuntimeError, TypeError):
                pass  # A disconnected monitor may already have been destroyed.
        self._screen = screen
        if screen is not None:
            screen.availableGeometryChanged.connect(self._available_changed)
        self.fit_to_screen(initial=False)

    def _available_changed(self, _geometry) -> None:
        self.fit_to_screen(initial=False)

    def fit_to_screen(self, *, initial: bool) -> None:
        """Use the active screen's logical available area, including taskbar limits."""
        screen = self.window.screen()
        if screen is None:
            return
        available = screen.availableGeometry()
        width, height = max(1, available.width() - 32), max(1, available.height() - 64)
        self.window.setMinimumSize(
            min(round(1180 * min(self.percent, 100) / 100), width),
            min(round(720 * min(self.percent, 100) / 100), height),
        )
        # Larger text must not force a larger minimum window. This screen-aware
        # method alone owns the root constraint, avoiding transient resize jumps.
        if not self.window.isMaximized() and not self.window.isFullScreen():
            desired = QSize(1540, 940) if initial else self.window.size()
            self.window.resize(min(desired.width(), width), min(desired.height(), height))
            position = self.window.pos()
            self.window.move(
                max(available.left(), min(position.x(), available.right() - self.window.width())),
                max(available.top(), min(position.y(), available.bottom() - self.window.height())),
            )
