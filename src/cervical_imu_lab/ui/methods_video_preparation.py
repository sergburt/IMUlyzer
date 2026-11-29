"""Coalesced, bounded, generation-safe Methods reference preparation."""

from concurrent.futures import CancelledError, ThreadPoolExecutor
from time import perf_counter

from PySide6.QtCore import QTimer

from cervical_imu_lab.services.methods_video_preparation import ReferencePreparation

_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="methods-video-reference")


class MethodsReferenceLoader:
    def __init__(self, owner):
        self.owner = owner
        self.key = None
        self.result = None
        self.error = None
        self.pending = None
        self.future = None
        self.job = None
        self.job_key = None
        self.stopped = False
        self.started = 0.0
        self.timer = QTimer(owner)
        self.timer.setInterval(50)
        self.timer.timeout.connect(self.poll)
        owner.destroyed.connect(self.shutdown)

    def request(self, key, parent, inputs):
        if self.stopped or key == self.key:
            return
        if self.job is not None:
            self.job.cancel.set()
        if self.future is not None:
            self.future.cancel()
        self.key, self.result, self.error = key, None, None
        self.pending = (key, ReferencePreparation(parent, inputs))
        self.timer.start()  # Defer submission until the GUI event loop runs.

    def clear(self):
        self.key, self.result, self.error, self.pending = None, None, None, None
        if self.job is not None:
            self.job.cancel.set()
        if self.future is not None:
            self.future.cancel()
        elif not self.stopped:
            self.timer.stop()

    def poll(self):
        if self.stopped:
            return
        if self.future is not None and self.future.done():
            future, key = self.future, self.job_key
            self.future, self.job = None, None
            try:
                value = future.result()
            except CancelledError:
                pass
            except Exception as exc:
                if key == self.key:
                    self.error = str(exc)
            else:
                if key == self.key:
                    self.result = value
            self.owner.refresh_video_reference()  # Recheck bindings before exposure.
        if self.future is None and self.pending is not None:
            self.job_key, self.job = self.pending
            self.pending = None
            self.started = perf_counter()
            self.future = _EXECUTOR.submit(self.job.run)
        if self.future is None:
            self.timer.stop()
        elif self.job_key == self.key:
            self.owner.comparison_reference_status.setText(
                f"{self.job.progress} · {perf_counter() - self.started:.1f} s"
            )

    def ready(self, key):
        if key != self.key or self.result is None:
            if key == self.key and self.error:
                raise ValueError(self.error)
            raise ValueError("Preparing video reference in background; check setup when ready")
        return self.result

    def shutdown(self, *_args):
        if self.stopped:
            return
        self.stopped = True
        self.clear()
        self.timer.stop()
