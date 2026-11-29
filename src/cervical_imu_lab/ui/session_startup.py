"""Deferred startup and bounded event-loop latency observations."""

from time import monotonic

from PySide6.QtCore import QTimer

from cervical_imu_lab.loading_diagnostics import loading_event, loading_stage


def start_session_restore(window):
    loading_event("GUI event loop entered; session preparation pending")
    timer = QTimer(window)
    timer.setInterval(250)
    previous = monotonic()
    samples = 0
    finished = False

    def tick():
        nonlocal previous, samples
        now = monotonic()
        delay_ms = max(0, (now - previous) * 1000 - timer.interval())
        previous = now
        loading_event("Startup event-loop latency", delay_ms=round(delay_ms, 1),
                      restoration_complete=finished)
        if finished:
            samples += 1
            if samples >= 12:
                timer.stop()
                timer.deleteLater()
                loading_event("Startup responsiveness sampling completed")

    timer.timeout.connect(tick)
    timer.start()
    try:
        with loading_stage("Deferred startup session restoration"):
            restored = window.sessions.restore_last_session()
            finish_media = getattr(window, "_finish_startup_media_initialization", None)
            if finish_media is not None:
                finish_media(restored=bool(restored))
        if getattr(window.sessions, "_installation_failure", None):
            loading_event("Session workspace quarantined; choose New or Open")
        else:
            deferred = getattr(window, "_deferred_workspace", None)
            loading_event("Active workspace ready", restored_saved_session=bool(restored),
                          readiness="metadata_catalogue" if deferred is not None else "restored_workspace",
                          numerical_views_deferred=list(deferred.states) if deferred is not None else [])
    finally:
        finished = True
