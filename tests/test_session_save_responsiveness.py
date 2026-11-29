from threading import get_ident
from time import sleep

import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QMainWindow

from test_session_controller import window as _window
from cervical_imu_lab.ui.session_save_io import SessionSaveIO, save_io

window = _window


def test_worker_io_keeps_qt_timers_alive_and_propagates_errors(qtbot):
    parent = QMainWindow()
    qtbot.addWidget(parent)
    ticks = []
    timer = QTimer(parent)
    timer.setInterval(10)
    timer.timeout.connect(lambda: ticks.append(get_ident()))
    main_thread = get_ident()

    def operation():
        sleep(.2)
        return get_ident()

    timer.start()
    with SessionSaveIO(parent) as io:
        assert save_io("Slow disk test", operation) != main_thread
        assert len(ticks) >= 5 and set(ticks) == {main_thread}
        io.dialog.reject()
        assert io.dialog.isVisible()  # Cannot unlock editing mid-snapshot.
        with pytest.raises(OSError, match="disk full"):
            io.run("Failure test", lambda: (_ for _ in ()).throw(OSError("disk full")))
    timer.stop()
    assert save_io("Outside save", get_ident) == main_thread


def test_controller_captures_widgets_on_ui_but_serializes_off_thread(window, monkeypatch):
    import cervical_imu_lab.ui.session_bindings as bindings
    from cervical_imu_lab.services import RunMode
    sessions = window.sessions
    assert sessions.new("Responsive save", "imu")
    main_thread = get_ident()
    controls, serializers, ticks = [], [], []
    # Indexed RUN history is the unconditional session serializer; tracking
    # bundles are optional and absent in this IMU-only fixture.
    original_capture, original_save = bindings.capture_controls, bindings.save_session_history

    def capture(*args, **kwargs):
        controls.append(get_ident())
        return original_capture(*args, **kwargs)

    def serialize(*args, **kwargs):
        serializers.append(get_ident())
        sleep(.15)
        return original_save(*args, **kwargs)

    monkeypatch.setattr(bindings, "capture_controls", capture)
    monkeypatch.setattr(bindings, "save_session_history", serialize)
    timer = QTimer(window)
    timer.setInterval(10)
    def tick():
        ticks.append(sessions._saving)
        assert not sessions.can_close()
        assert window.start_run(RunMode.PREVIEW) is None
    timer.timeout.connect(tick)
    timer.start()
    try:
        assert sessions.save()
    finally:
        timer.stop()
    assert controls and set(controls) == {main_thread}
    assert serializers and all(thread != main_thread for thread in serializers)
    assert len(ticks) >= 5 and all(ticks)
    assert not sessions._saving


def test_failed_background_commit_retains_previous_revision(window, monkeypatch):
    sessions = window.sessions
    assert sessions.new("Save failure", "imu")
    previous = dict(sessions.record)
    before = (sessions._snapshot_dir / "manifest.json").read_bytes()
    sessions.dirty = True
    def fail(*_args, **_kwargs):
        raise OSError("disk full")
    monkeypatch.setattr(sessions.store, "save_snapshot", fail)
    with pytest.raises(OSError, match="disk full"):
        sessions.save()
    assert not sessions._saving and sessions.dirty
    assert sessions.record == previous
    assert (sessions._snapshot_dir / "manifest.json").read_bytes() == before


def test_queued_data_change_during_save_is_not_marked_clean(window, monkeypatch):
    import cervical_imu_lab.ui.session_bindings as bindings
    sessions = window.sessions
    assert sessions.new("Late update", "imu")
    original = bindings.save_tracking_bundle
    def slow(*args, **kwargs):
        sleep(.15)
        return original(*args, **kwargs)
    monkeypatch.setattr(bindings, "save_tracking_bundle", slow)
    QTimer.singleShot(20, sessions.changed)
    assert sessions.save()
    assert sessions.dirty
