"""Local Qt/Agg canvas with observational, load-scoped actual drawing timings."""

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as _FigureCanvasQTAgg
from shiboken6 import isValid

from cervical_imu_lab.loading_diagnostics import loading_stage


class FigureCanvasQTAgg(_FigureCanvasQTAgg):
    """Render identically; time execution of draw, not draw_idle scheduling.

    No cancellation observer runs inside the Qt paint callback. Outside an
    active loading span this adds no log entries. Backend classes are untouched.
    """

    def draw(self):
        # Explicit draws (including exports and pixel inspection) are never
        # deferred. Only queued preview painting waits for the transaction.
        self._loading_draw_deferred = False
        with loading_stage("Draw scientific figure canvas", nested_only=True, observe=False):
            return super().draw()

    def _draw_idle(self):
        # Matplotlib queues a Python bound callback without a QObject context.
        # A failed/retired workspace can destroy its canvas before it is called.
        # Do not ask Qt for the parent of an already-deleted native widget.
        if not isValid(self):
            self._draw_pending = self._loading_draw_deferred = False
            return
        if getattr(self.window(), "_session_restoring", False):
            if self._draw_pending:
                self._loading_draw_deferred = True
                self._draw_pending = False
            return
        if getattr(self, "_loading_draw_deferred", False):
            self._loading_draw_deferred = False
            self._draw_pending = True
        return super()._draw_idle()

    def showEvent(self, event):  # noqa: N802
        super().showEvent(event)
        if getattr(self, "_loading_draw_deferred", False):
            self.draw_idle()


def resume_deferred_figure_draws(root):
    """One post-transaction preview request; hidden canvases wait for show."""
    if root is None:
        return
    for canvas in root.findChildren(FigureCanvasQTAgg):
        if getattr(canvas, "_loading_draw_deferred", False) and canvas.isVisible():
            canvas.draw_idle()
