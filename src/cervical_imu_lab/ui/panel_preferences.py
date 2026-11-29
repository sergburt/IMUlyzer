"""Presentation-only resizable cohort panel preferences, independent of results."""

from PySide6.QtCore import QEvent, QObject, QTimer


class CohortPanelPreferences(QObject):
    PREFIX = "appearance/analysis_cohort/"

    def __init__(self, workspace, splitter, card, settings):
        super().__init__(workspace)
        self.splitter, self.card, self.settings = splitter, card, settings
        self.ready = False
        self.ratio = 0.35
        self.collapsed = True
        if settings is not None:
            self.collapsed = settings.value(self.PREFIX + "collapsed", True, type=bool)
            try:
                self.ratio = min(0.8, max(0.15, float(settings.value(self.PREFIX + "fraction", 0.35))))
            except (TypeError, ValueError):
                pass
        card.setProperty("dynamicLayoutSize", True)
        splitter.setProperty("sessionTransient", True)
        card.collapsedChanged.connect(self._collapsed)
        splitter.splitterMoved.connect(self._moved)
        workspace.installEventFilter(self)
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.apply)

    def eventFilter(self, watched, event):  # noqa: N802
        if event.type() == QEvent.Type.Show and not self.ready:
            self.timer.start(0)
        return False

    def apply(self):
        self.card.set_collapsed(self.collapsed)
        total = max(1, sum(self.splitter.sizes()))
        header = self.card.minimumSizeHint().height()
        self.card.setMaximumHeight(header if self.collapsed else 16777215)
        first = header if self.collapsed else round(total * self.ratio)
        self.splitter.setSizes([first, max(1, total - first)])
        self.ready = True

    def _collapsed(self, collapsed):
        if not self.ready:
            return
        self.collapsed = collapsed
        self.timer.start(0)
        self._save()

    def _moved(self, *_):
        if self.ready and not self.collapsed:
            sizes = self.splitter.sizes()
            if sum(sizes):
                self.ratio = sizes[0] / sum(sizes)
                self._save()

    def _save(self):
        if self.settings is not None:
            self.settings.setValue(self.PREFIX + "collapsed", self.collapsed)
            self.settings.setValue(self.PREFIX + "fraction", self.ratio)
            self.settings.sync()
