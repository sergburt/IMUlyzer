"""Stable navigation through consolidated workspaces; no numerical side effects."""

from PySide6.QtWidgets import QTabBar, QTabWidget, QWidget


class EqualWidthTabBar(QTabBar):
    def tabSizeHint(self, index):  # noqa: N802
        size = super().tabSizeHint(index)
        size.setWidth(
            max(
                (super(EqualWidthTabBar, self).tabSizeHint(row).width() for row in range(self.count())),
                default=size.width(),
            )
        )
        size.setHeight(
            max(
                (super(EqualWidthTabBar, self).tabSizeHint(row).height() for row in range(self.count())),
                default=size.height(),
            )
        )
        return size


class WorkspaceTabs(QTabWidget):
    """Keep legacy widget navigation working after those views become nested."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setTabBar(EqualWidthTabBar(self))
        self.tabBar().setExpanding(False)

    def setCurrentWidget(self, widget: QWidget) -> None:  # noqa: N802
        if self.indexOf(widget) >= 0:
            super().setCurrentWidget(widget)
            return
        for index in range(self.count()):
            owner = self.widget(index)
            if owner.isAncestorOf(widget):
                super().setCurrentWidget(owner)
                chain = []
                current = widget
                while current is not None and current is not owner:
                    chain.append(current)
                    current = current.parentWidget()
                for nested in reversed(chain):
                    parent = nested.parentWidget()
                    if parent is not None and isinstance(parent.parentWidget(), QTabWidget):
                        tabs = parent.parentWidget()
                        if tabs.indexOf(nested) >= 0:
                            tabs.setCurrentWidget(nested)
                return


VIEW_OWNERS = {
    "project": ("data_qc", "qc"),
    "calibration": ("data_qc", "calibration"),
    "algorithm": ("processing", None),
    "overlay": ("analysis", "explore"),
    "differences": ("analysis", "repeatability"),
    "analysis": ("analysis", "explore"),
    "distributions": ("analysis", "distributions"),
    "runs": ("sessions", "runs"),
    "imu_comparison": ("methods", "comparison"),
    "saved_run_comparison": ("methods", "saved_runs"),
    "smoothing": ("methods", "smoothing"),
    "video_tracking": ("video", None),
    "model3d": ("model3d", None),
}
