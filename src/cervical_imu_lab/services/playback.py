"""Shared monotonic playback clock used by every workbench tab."""

from __future__ import annotations

from time import perf_counter

from PySide6.QtCore import QObject, Qt, QTimer, Signal, Slot


class PlaybackClock(QObject):
    timeChanged = Signal(float)
    rangeChanged = Signal(float, float)
    playingChanged = Signal(bool)
    speedChanged = Signal(float)

    def __init__(self, parent: QObject | None = None, *, fps: int = 40) -> None:
        super().__init__(parent)
        self._minimum = 0.0
        self._maximum = 1.0
        self._time = 0.0
        self._speed = 1.0
        self._loop = True
        self._last_tick = perf_counter()
        self._timer = QTimer(self)
        self._timer.setTimerType(Qt.TimerType.PreciseTimer)
        self._timer.setInterval(max(8, int(round(1000 / max(1, fps)))))
        self._timer.timeout.connect(self._advance)

    @property
    def time(self) -> float:
        return self._time

    @property
    def minimum(self) -> float:
        return self._minimum

    @property
    def maximum(self) -> float:
        return self._maximum

    @property
    def speed(self) -> float:
        return self._speed

    @property
    def is_playing(self) -> bool:
        return self._timer.isActive()

    @property
    def loop(self) -> bool:
        return self._loop

    @Slot(float, float)
    def set_range(self, minimum: float, maximum: float) -> None:
        minimum = float(minimum)
        maximum = float(maximum)
        if maximum <= minimum:
            maximum = minimum + 1e-9
        changed = minimum != self._minimum or maximum != self._maximum
        self._minimum, self._maximum = minimum, maximum
        if changed:
            self.rangeChanged.emit(minimum, maximum)
        self.seek(self._time)

    @Slot(float)
    def seek(self, value: float) -> None:
        value = max(self._minimum, min(self._maximum, float(value)))
        if value != self._time:
            self._time = value
            self.timeChanged.emit(value)

    @Slot()
    def play(self) -> None:
        if self.is_playing:
            return
        if self._time >= self._maximum:
            self.seek(self._minimum)
        self._last_tick = perf_counter()
        self._timer.start()
        self.playingChanged.emit(True)

    @Slot()
    def pause(self) -> None:
        if not self.is_playing:
            return
        self._timer.stop()
        self.playingChanged.emit(False)

    @Slot()
    def toggle(self) -> None:
        self.pause() if self.is_playing else self.play()

    @Slot(float)
    def set_speed(self, speed: float) -> None:
        speed = max(0.05, min(8.0, float(speed)))
        if speed != self._speed:
            self._speed = speed
            self.speedChanged.emit(speed)

    @Slot(bool)
    def set_loop(self, loop: bool) -> None:
        self._loop = bool(loop)

    def step(self, seconds: float) -> None:
        self.seek(self._time + float(seconds))

    @Slot()
    def _advance(self) -> None:
        now = perf_counter()
        delta = max(0.0, now - self._last_tick) * self._speed
        self._last_tick = now
        target = self._time + delta
        if target > self._maximum:
            if self._loop:
                span = self._maximum - self._minimum
                target = self._minimum + ((target - self._minimum) % span)
            else:
                target = self._maximum
                self.pause()
        self.seek(target)
