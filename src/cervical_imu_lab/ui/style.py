"""Visual language for the desktop scientific workbench."""

from __future__ import annotations

from PySide6.QtCore import Qt, QTimer, Signal, Slot
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from . import control_icons_rc  # noqa: F401 - register embedded Qt resources

COLORS = {
    "navy": "#102A43",
    "blue": "#2563EB",
    "teal": "#0F766E",
    "cyan": "#0891B2",
    "orange": "#D97706",
    "red": "#B91C1C",
    "purple": "#7C3AED",
    "ink": "#243B53",
    "muted": "#627D98",
    "line": "#D9E2EC",
    "panel": "#FFFFFF",
    "background": "#F5F8FC",
    "soft_blue": "#EAF2FF",
    "soft_teal": "#E7F6F3",
    "soft_orange": "#FFF4E5",
    "soft_red": "#FDECEC",
}

PLOT_COLORS = (
    COLORS["blue"],
    COLORS["teal"],
    COLORS["orange"],
    COLORS["purple"],
    COLORS["cyan"],
    "#DB2777",
    "#4D7C0F",
    "#475569",
)


class CollapsibleCard(QFrame):
    """Card whose body can release space to a neighboring splitter pane."""

    collapsedChanged = Signal(bool)

    def __init__(
        self,
        title: str,
        parent: QWidget | None = None,
        *,
        margins: int = 12,
        spacing: int = 8,
        collapsible: bool = True,
    ) -> None:
        super().__init__(parent)
        self.setProperty("card", True)
        self._title = title
        self._collapsed = False
        self._collapsible = collapsible
        self._bound_splitter: QSplitter | None = None
        self._splitter_index = 0
        self._expansion_index = 0
        self._expanded_splitter_sizes: tuple[int, ...] | None = None

        outer = QVBoxLayout(self)
        outer.setContentsMargins(margins, margins, margins, margins)
        outer.setSpacing(spacing)
        self.header_layout = QHBoxLayout()
        self.title_label = section_label(title)
        self.header_layout.addWidget(self.title_label)
        self.header_layout.addStretch(1)
        self.toggle_button = QPushButton("Collapse")
        self.toggle_button.setCheckable(True)
        self.toggle_button.setAccessibleName(f"Collapse {title}")
        self.toggle_button.setToolTip(f"Collapse {title} and enlarge the neighboring view")
        self.toggle_button.toggled.connect(self.set_collapsed)
        self.header_layout.addWidget(self.toggle_button)
        self.toggle_button.setVisible(collapsible)
        outer.addLayout(self.header_layout)

        self.content_widget = QWidget(self)
        self.content_layout = QVBoxLayout(self.content_widget)
        self.content_layout.setContentsMargins(0, 0, 0, 0)
        self.content_layout.setSpacing(spacing)
        outer.addWidget(self.content_widget, 1)

    @property
    def is_collapsed(self) -> bool:
        return self._collapsed

    def add_header_widget(self, widget: QWidget) -> None:
        """Add a control immediately before the collapse button."""

        self.header_layout.insertWidget(self.header_layout.count() - 1, widget)

    def bind_splitter(
        self,
        splitter: QSplitter,
        *,
        section_index: int,
        expansion_index: int,
    ) -> None:
        """Give released height to ``expansion_index`` when this card collapses."""

        if section_index == expansion_index:
            raise ValueError("collapsible and expansion splitter indices must differ")
        self._bound_splitter = splitter
        self._splitter_index = int(section_index)
        self._expansion_index = int(expansion_index)

    @Slot(bool)
    def set_collapsed(self, collapsed: bool) -> None:
        if not self._collapsible:
            return
        collapsed = bool(collapsed)
        changed = collapsed != self._collapsed
        splitter = self._bound_splitter
        if changed and collapsed and splitter is not None:
            sizes = tuple(int(size) for size in splitter.sizes())
            if sizes and sum(sizes) > 0:
                self._expanded_splitter_sizes = sizes

        self._collapsed = collapsed
        self.content_widget.setHidden(collapsed)
        blocked = self.toggle_button.blockSignals(True)
        self.toggle_button.setChecked(collapsed)
        self.toggle_button.setText("Expand" if collapsed else "Collapse")
        self.toggle_button.setToolTip(
            f"{'Expand' if collapsed else 'Collapse'} {self._title}"
        )
        self.toggle_button.setAccessibleName(self.toggle_button.toolTip())
        self.toggle_button.blockSignals(blocked)
        if not changed:
            return
        self.updateGeometry()
        if splitter is not None:
            QTimer.singleShot(0, self._resize_bound_splitter)
        self.collapsedChanged.emit(collapsed)

    @Slot()
    def _resize_bound_splitter(self) -> None:
        splitter = self._bound_splitter
        if splitter is None or splitter.count() <= max(
            self._splitter_index, self._expansion_index
        ):
            return
        sizes = [int(size) for size in splitter.sizes()]
        total = sum(sizes)
        if total <= 0:
            return
        if self._collapsed:
            collapsed_extent = max(1, int(self.minimumSizeHint().height()))
            recovered = max(0, sizes[self._splitter_index] - collapsed_extent)
            sizes[self._splitter_index] = collapsed_extent
            sizes[self._expansion_index] += recovered
            splitter.setSizes(sizes)
            return

        saved = self._expanded_splitter_sizes
        self._expanded_splitter_sizes = None
        if saved is None or sum(saved) <= 0 or len(saved) != len(sizes):
            return
        scale = total / float(sum(saved))
        splitter.setSizes([max(1, round(size * scale)) for size in saved])


def workbench_stylesheet() -> str:
    return f"""
    QMainWindow, QWidget#workbenchRoot {{
        background: {COLORS["background"]};
        color: {COLORS["ink"]};
        font-family: "Segoe UI", "Arial";
        font-size: 10pt;
    }}
    QFrame#topHeader {{
        background: {COLORS["navy"]};
        border: none;
    }}
    QLabel#appTitle {{
        color: white;
        font-size: 18pt;
        font-weight: 650;
    }}
    QLabel#appSubtitle {{ color: #C9D8E8; font-size: 9pt; }}
    QFrame[card="true"] {{
        background: {COLORS["panel"]};
        border: 1px solid {COLORS["line"]};
        border-radius: 8px;
    }}
    QLabel[sectionTitle="true"] {{
        color: {COLORS["navy"]};
        font-size: 11pt;
        font-weight: 650;
    }}
    QLabel[muted="true"] {{ color: {COLORS["muted"]}; }}
    QLabel[badge="true"] {{
        border-radius: 8px;
        padding: 3px 8px;
        font-size: 8pt;
        font-weight: 650;
    }}
    QLabel#evidenceBadge {{
        color: #7C2D12;
        background: #FFEDD5;
        border: 1px solid #FDBA74;
    }}
    QLabel#frameBadge {{
        color: #155E75;
        background: #CFFAFE;
        border: 1px solid #67E8F9;
    }}
    QLabel#previewBadge {{
        color: #7C2D12;
        background: {COLORS["soft_orange"]};
        border: 1px solid #F9C97C;
    }}
    QLabel#committedBadge {{
        color: #115E59;
        background: {COLORS["soft_teal"]};
        border: 1px solid #7DD3C7;
    }}
    QTabWidget::pane {{
        border: 1px solid {COLORS["line"]};
        background: {COLORS["background"]};
        top: -1px;
    }}
    QTabBar::tab {{
        background: #E9EFF6;
        color: #486581;
        border: 1px solid {COLORS["line"]};
        padding: 9px 13px;
        margin-right: 2px;
        min-width: 104px;
    }}
    QTabBar::tab:selected {{
        background: white;
        color: {COLORS["navy"]};
        border-top: 3px solid {COLORS["teal"]};
        font-weight: 650;
    }}
    QTabBar::tab:hover:!selected {{ background: #F2F6FA; }}
    QPushButton {{
        background: white;
        color: {COLORS["navy"]};
        border: 1px solid #BCCCDC;
        border-radius: 5px;
        padding: 6px 11px;
        min-height: 19px;
    }}
    QPushButton:hover {{ background: #EDF4FA; border-color: #829AB1; }}
    QPushButton:pressed {{ background: #D9E7F2; }}
    QPushButton:disabled {{ color: #9FB3C8; background: #F5F7FA; }}
    QPushButton[primary="true"] {{
        background: {COLORS["teal"]};
        color: white;
        border-color: {COLORS["teal"]};
        font-weight: 650;
    }}
    QPushButton[primary="true"]:enabled:hover {{ background: #0D6B64; }}
    QPushButton[primary="true"]:disabled {{
        color: #829AB1; background: #E4E7EB; border-color: #BCCCDC;
    }}
    QPushButton[danger="true"] {{ color: {COLORS["red"]}; border-color: #F0A6A6; }}
    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
        background: white;
        border: 1px solid #BCCCDC;
        border-radius: 4px;
        padding: 4px 6px;
        min-height: 21px;
    }}
    QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
        border: 1px solid {COLORS["blue"]};
    }}
    QSpinBox, QDoubleSpinBox {{ padding-right: 24px; }}
    QSpinBox::up-button, QDoubleSpinBox::up-button {{
        subcontrol-origin: border;
        subcontrol-position: top right;
        width: 22px;
        border-left: 1px solid #BCCCDC;
        border-bottom: 1px solid #BCCCDC;
    }}
    QSpinBox::down-button, QDoubleSpinBox::down-button {{
        subcontrol-origin: border;
        subcontrol-position: bottom right;
        width: 22px;
        border-left: 1px solid #BCCCDC;
    }}
    QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
    QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{
        background: {COLORS["soft_blue"]};
    }}
    QSpinBox::up-arrow, QDoubleSpinBox::up-arrow,
    QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
        width: 9px;
        height: 7px;
    }}
    QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ image: url(:/controls/spin-up.svg); }}
    QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ image: url(:/controls/spin-down.svg); }}
    QTableView, QTreeView {{
        background: white;
        alternate-background-color: #F7FAFC;
        border: 1px solid {COLORS["line"]};
        border-radius: 5px;
        gridline-color: #E8EEF5;
        selection-background-color: #DCEAFF;
        selection-color: {COLORS["navy"]};
    }}
    QHeaderView::section {{
        background: #EEF3F8;
        color: #334E68;
        border: none;
        border-right: 1px solid {COLORS["line"]};
        border-bottom: 1px solid {COLORS["line"]};
        padding: 6px;
        font-weight: 650;
    }}
    QGroupBox {{
        color: {COLORS["navy"]};
        font-weight: 650;
        border: 1px solid {COLORS["line"]};
        border-radius: 6px;
        margin-top: 12px;
        padding-top: 8px;
        background: white;
    }}
    QGroupBox::title {{ subcontrol-origin: margin; left: 9px; padding: 0 4px; }}
    QScrollArea {{ border: none; background: transparent; }}
    QProgressBar {{
        border: 1px solid {COLORS["line"]};
        border-radius: 4px;
        background: white;
        text-align: center;
        min-height: 16px;
    }}
    QProgressBar::chunk {{ background: {COLORS["teal"]}; border-radius: 3px; }}
    QSlider::groove:horizontal {{ height: 4px; background: #C8D6E5; border-radius: 2px; }}
    QSlider::handle:horizontal {{
        background: {COLORS["blue"]}; border: 1px solid white;
        width: 14px; margin: -6px 0; border-radius: 7px;
    }}
    QTextEdit, QPlainTextEdit {{
        background: white;
        border: 1px solid {COLORS["line"]};
        border-radius: 5px;
        font-family: "Cascadia Mono", "Consolas";
        font-size: 9pt;
    }}
    QStatusBar {{ background: white; color: {COLORS["muted"]}; }}
    QSplitter::handle {{ background: #DCE5EE; }}
    QToolTip {{ color: {COLORS["ink"]}; background: white; border: 1px solid #9FB3C8; }}
    """


def make_card(
    parent: QWidget | None = None, *, margins: int = 12, spacing: int = 8
) -> tuple[QFrame, QVBoxLayout]:
    card = QFrame(parent)
    card.setProperty("card", True)
    layout = QVBoxLayout(card)
    layout.setContentsMargins(margins, margins, margins, margins)
    layout.setSpacing(spacing)
    return card, layout


def section_label(text: str, parent: QWidget | None = None) -> QLabel:
    label = QLabel(text, parent)
    label.setProperty("sectionTitle", True)
    return label


def muted_label(text: str, parent: QWidget | None = None, *, word_wrap: bool = True) -> QLabel:
    label = QLabel(text, parent)
    label.setProperty("muted", True)
    label.setWordWrap(word_wrap)
    return label


def badge(text: str, object_name: str, parent: QWidget | None = None) -> QLabel:
    label = QLabel(text, parent)
    label.setProperty("badge", True)
    label.setObjectName(object_name)
    label.setAlignment(Qt.AlignmentFlag.AlignCenter)
    return label
