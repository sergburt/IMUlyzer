"""Generation-aware nonblocking computation service for Qt views."""

from __future__ import annotations

import traceback
from collections.abc import Callable
from dataclasses import replace
from threading import Event, Lock

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal, Slot

from .algorithm_adapter import ComputationCancelled, WorkbenchAdapter
from .models import RunRequest, RunResult


class _WorkerSignals(QObject):
    progress = Signal(int, float, str)
    result = Signal(int, object)
    failed = Signal(int, str, str)
    cancelled = Signal(int)
    finished = Signal(int)


class _ComputeRunnable(QRunnable):
    def __init__(
        self,
        adapter: WorkbenchAdapter,
        request: RunRequest,
        cancel_event: Event,
    ) -> None:
        super().__init__()
        self.adapter = adapter
        self.request = request
        self.cancel_event = cancel_event
        self.signals = _WorkerSignals()
        self.setAutoDelete(True)

    @Slot()
    def run(self) -> None:
        generation = self.request.generation_id

        def progress(value: float, message: str) -> None:
            self.signals.progress.emit(generation, max(0.0, min(1.0, value)), message)

        try:
            result = self.adapter.compute(self.request, self.cancel_event, progress)
            if not isinstance(result, RunResult):
                raise TypeError("adapter.compute() must return RunResult")
            if result.generation_id != generation:
                raise ValueError("adapter result generation_id does not match its request")
            if result.mode is not self.request.mode:
                raise ValueError("adapter result mode does not match its request")
            if self.request.context:
                result = replace(
                    result,
                    context={**self.request.context, **result.context},
                )
            if self.cancel_event.is_set():
                self.signals.cancelled.emit(generation)
            else:
                self.signals.result.emit(generation, result)
        except ComputationCancelled:
            self.signals.cancelled.emit(generation)
        except Exception as exc:  # pragma: no cover - traceback path is UI surfaced
            self.signals.failed.emit(generation, str(exc), traceback.format_exc())
        finally:
            self.signals.finished.emit(generation)


class GenerationJobManager(QObject):
    """Submit calculations while guaranteeing that stale results stay hidden."""

    started = Signal(int, str)
    progress = Signal(int, float, str)
    resultReady = Signal(int, object)
    failed = Signal(int, str, str)
    cancelled = Signal(int)
    busyChanged = Signal(bool)

    def __init__(
        self,
        adapter: WorkbenchAdapter,
        parent: QObject | None = None,
        *,
        max_threads: int = 2,
    ) -> None:
        super().__init__(parent)
        self._adapter = adapter
        self._pool = QThreadPool(self)
        self._pool.setMaxThreadCount(max(1, max_threads))
        self._lock = Lock()
        self._generation = 0
        self._active: dict[int, Event] = {}

    @property
    def current_generation(self) -> int:
        with self._lock:
            return self._generation

    @property
    def is_busy(self) -> bool:
        with self._lock:
            return bool(self._active)

    def restore_generation(self, generation: int) -> None:
        """Continue numbering after a saved session without launching any work."""
        if type(generation) is not int or generation < 0:
            raise ValueError("saved generation must be a non-negative integer")
        with self._lock:
            if self._active:
                raise RuntimeError("cannot restore generation while workers are active")
            self._generation = max(self._generation, generation)

    def submit(self, request_factory: Callable[[int], RunRequest]) -> int:
        """Cancel obsolete work, assign a generation, and queue a new request."""

        with self._lock:
            for event in self._active.values():
                event.set()
            self._generation += 1
            generation = self._generation
            cancel_event = Event()
            self._active[generation] = cancel_event
        request = request_factory(generation)
        if request.generation_id != generation:
            request = replace(request, generation_id=generation)
        runnable = _ComputeRunnable(self._adapter, request, cancel_event)
        runnable.signals.progress.connect(self._on_progress)
        runnable.signals.result.connect(self._on_result)
        runnable.signals.failed.connect(self._on_failed)
        runnable.signals.cancelled.connect(self._on_cancelled)
        runnable.signals.finished.connect(self._on_finished)
        self.started.emit(generation, request.mode.value)
        self.busyChanged.emit(True)
        self._pool.start(runnable)
        return generation

    @Slot()
    def cancel_current(self) -> None:
        with self._lock:
            event = self._active.get(self._generation)
        if event is not None:
            event.set()

    @Slot(int, float, str)
    def _on_progress(self, generation: int, value: float, message: str) -> None:
        if generation == self.current_generation:
            self.progress.emit(generation, value, message)

    @Slot(int, object)
    def _on_result(self, generation: int, result: RunResult) -> None:
        if generation == self.current_generation:
            self.resultReady.emit(generation, result)

    @Slot(int, str, str)
    def _on_failed(self, generation: int, message: str, details: str) -> None:
        if generation == self.current_generation:
            self.failed.emit(generation, message, details)

    @Slot(int)
    def _on_cancelled(self, generation: int) -> None:
        if generation == self.current_generation:
            self.cancelled.emit(generation)

    @Slot(int)
    def _on_finished(self, generation: int) -> None:
        with self._lock:
            self._active.pop(generation, None)
            busy = bool(self._active)
        self.busyChanged.emit(busy)

    def shutdown(self, timeout_ms: int = 1500) -> bool:
        with self._lock:
            for event in self._active.values():
                event.set()
        self._pool.clear()
        return bool(self._pool.waitForDone(timeout_ms))
