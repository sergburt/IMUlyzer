"""Explicit historical tracking selection; no numerical transparent proxy."""

import numpy as np

from cervical_imu_lab.persistence.video_history import TrackingHistoryDescriptor


def resolve_detached_tracking(window, value):
    """Read-only array browser does not require the original movie to be online."""
    tab = window.video_tracking_tab
    catalogue = (getattr(tab, "_session_tracking_catalogue", None)
                 or getattr(tab, "_session_detached_tracking", {}).get("_history_catalogue"))
    if catalogue is None:
        raise ValueError("Historical tracking catalogue is unavailable")
    return _resolve_in_worker(tab, value, lambda: catalogue.resolve(value))


def resolve_tracking(tab, value):
    if not isinstance(value, TrackingHistoryDescriptor):
        return value
    catalogue = (getattr(tab, "_session_tracking_catalogue", None)
                 or getattr(tab, "_session_detached_tracking", {}).get("_history_catalogue"))
    if catalogue is None:
        raise ValueError("Historical tracking catalogue is unavailable")
    # Capture UI-owned binding before dispatch/event pumping. The worker never
    # reads a changing tab, nor aliases its mutable timestamp buffer.
    times = np.array(getattr(tab, "_timestamps", ()), dtype=float, copy=True)
    times.setflags(write=False)
    source = str(getattr(tab, "_video_sha256", "") or "").lower()

    def resolve():
        result = catalogue.resolve(value)
        indices = result.frame_indices
        if not source or any(claim != source for claim in value.facts["source_video_claims"]):
            raise ValueError("Historical tracking belongs to another or unavailable source video")
        if (not len(times) or indices[-1] >= len(times)
                or not np.array_equal(result.timestamps_s, times[indices])):
            raise ValueError("Historical tracking frame timestamps differ from the exact source video")
        return result

    return _resolve_in_worker(tab, value, resolve)


def _resolve_in_worker(tab, value, resolve):
    from .session_load_io import SessionLoadIO, _current, load_data

    label = "Load and verify exact tracking revision " + value.identity
    if _current.get() is not None:
        return load_data(label, resolve)
    window = tab.window()
    controller = getattr(window, "sessions", None)
    restoring = getattr(window, "_session_restoring", False)
    loading = getattr(controller, "_loading", False)
    window._session_restoring = True
    if controller is not None:
        controller._loading = True
    try:
        with SessionLoadIO(window) as operation:
            from cervical_imu_lab.services.session_verification import session_verification_scope

            with session_verification_scope(cancel=operation.cancel, dispatch=operation.verify):
                return operation.run(label, resolve)
    finally:
        window._session_restoring = restoring
        if controller is not None:
            controller._loading = loading
