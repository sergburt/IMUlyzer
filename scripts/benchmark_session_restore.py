"""Offscreen, write-guarded restore benchmark of an existing saved session.

No computations or saves are permitted. All benchmark writes go to --output;
the supplied session, source recordings and live application remain untouched.
Run with PYTHONPATH=src and QT_QPA_PLATFORM=offscreen, using python -B.
"""

import argparse
import json
import os
import sys
import tempfile
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from time import perf_counter


def restored_selections(window):
    """Small display/identity snapshot; never materializes historical arrays."""
    return {
        "calibration_sensor": {
            "text": window.calibration_tab.sensor_selector.currentText(),
            "data": window.calibration_tab.sensor_selector.currentData(),
        },
        "methods_cohort": {
            "text": window.imu_comparison_tab.scope_detail_combo.currentText(),
            "data": window.imu_comparison_tab.scope_detail_combo.currentData(),
        },
        "analysis_run": (window.analysis_workspace.result.run_id
                         if window.analysis_workspace.result is not None else None),
    }


def pending_work(window):
    """Observe owner state only; do not stop, start or wait on scientific jobs."""
    return {
        "generation": bool(window.jobs.is_busy),
        "processing_setup": getattr(window, "_processing_setup_worker", None) is not None,
        "processing_video_overlay": (
            window.algorithm_tab.video_overlay._future is not None
            or window.algorithm_tab.video_overlay._pending is not None
        ),
        "analysis_preview": window.analysis_workspace._preview_future is not None,
        "publication_batch": window.stage14_tab._batch_future is not None,
        "methods": window.imu_comparison_tab._thread is not None,
        "video_tracking": window.video_tracking_tab._active_worker is not None,
        "model3d": window.video_tracking_tab._active_model3d_worker is not None,
        "video_pool": window.video_tracking_tab._pool.activeThreadCount(),
        "model3d_pool": window.video_tracking_tab._model3d_pool.activeThreadCount(),
        "validation_job": window.stage_k_tab._job_thread is not None,
        "validation_review": window.stage_k_tab._review_process is not None,
        "validation_report": bool(window.stage_k_tab.report_workspace.busy),
    }


def wait_for_qt(milliseconds):
    """Pump native Qt events while releasing Python's GIL for worker progress.

    QTest.qWait keeps the calling Python extension active and measurably starves
    small Python/hash worker operations; use the application's normal event loop.
    """
    from PySide6.QtCore import QEventLoop, QTimer

    loop = QEventLoop()
    timer = QTimer(loop)
    timer.setSingleShot(True)
    timer.timeout.connect(loop.quit)
    timer.start(max(1, int(milliseconds)))
    loop.exec()
    timer.stop()


@contextmanager
def capture_benchmark_dialogs(messages):
    """Never leave an unattended offscreen harness inside a modal message box."""
    from PySide6.QtWidgets import QMessageBox

    originals = {name: getattr(QMessageBox, name)
                 for name in ("warning", "information", "critical", "question")}
    try:
        for name in originals:
            def record(_parent, title, text, *_args, _kind=name, **_kwargs):
                messages.append({"kind": _kind, "title": str(title), "message": str(text)})
                return (QMessageBox.StandardButton.Cancel if _kind == "question"
                        else QMessageBox.StandardButton.Ok)
            setattr(QMessageBox, name, staticmethod(record))
        yield
    finally:
        for name, function in originals.items():
            setattr(QMessageBox, name, function)


def close_benchmark_window(window, *, timeout_s=30):
    """Respect close refusal, pump cancellation, retry; never claim success early."""
    started = perf_counter()
    messages, errors = [], []
    closed = False
    with capture_benchmark_dialogs(messages):
        while True:
            try:
                closed = bool(window.close())
            except Exception as exc:
                errors.append(f"{type(exc).__name__}: {exc}")
                break
            if closed or perf_counter() - started >= timeout_s:
                break
            wait_for_qt(100)
    return {"closed_safely": closed, "elapsed_s": perf_counter() - started,
            "dialogs": messages, "errors": errors, "forced_process_exit_required": not closed}


def exercise_ui(window, output, *, settle_timeout_s=30.0):
    """Observe actual tab clicks after restore timing, without requesting science.

    Unsupported/hidden tab targets fail immediately. Event-pumping waits are
    bounded; a synchronous Qt slot is not preemptible, so the outer benchmark
    process still requires its usual supervisor timeout.
    """
    from PySide6.QtCore import QPoint, Qt, QTimer, qInstallMessageHandler
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QToolButton

    exercise_started = perf_counter()
    before = restored_selections(window)
    before_bindings = {
        "video_sha256": window.video_tracking_tab._video_sha256,
        "model3d_revision": window.model3d_workspace.selected_revision_id(),
        "publication_figure": window.stage14_tab.selected_figure_id,
        "publication_source": window.stage14_tab._aux_ref,
    }
    errors, warnings, steps, gaps = [], [], [], []
    previous_hook = sys.excepthook
    last_tick = perf_counter()

    def exception(kind, value, _traceback):
        errors.append(f"{kind.__name__}: {value}")

    def message(kind, _context, value):
        if len(warnings) < 200:
            warnings.append({"type": str(kind), "message": value})

    def tick():
        nonlocal last_tick
        now = perf_counter()
        gaps.append(now - last_tick)
        last_tick = now

    targets = (
        "video_tracking_tab", "model3d_workspace", "algorithm_tab", "methods_workspace",
        "analysis_workspace", "stage_k_tab", "stage14_tab",
    )
    timer = QTimer(window)
    timer.setInterval(50)
    timer.timeout.connect(tick)
    original_message = qInstallMessageHandler(message)
    sys.excepthook = exception
    timer.start()
    dialogs = []
    dialog_guard = capture_benchmark_dialogs(dialogs)
    dialog_guard.__enter__()
    try:
        wait_for_qt(100)  # Complete queued layout before inspecting clickable tab rectangles.
        for attribute in targets:
            started = perf_counter()
            target = getattr(window, attribute)
            index = window.tabs.indexOf(target)
            bar = window.tabs.tabBar()
            label = window.tabs.tabText(index) if index >= 0 else attribute
            row = {"widget": attribute, "label": label, "pending_before": pending_work(window)}
            steps.append(row)
            rectangle = bar.tabRect(index)
            if index < 0 or not bar.isVisible() or not bar.isTabEnabled(index):
                raise RuntimeError(f"Unsupported tab click target: {label} "
                                   f"(index={index}, visible={bar.isVisible()}, "
                                   f"enabled={bar.isTabEnabled(index)}, rect={rectangle})")
            point = None
            for _ in range(window.tabs.count() * 2):
                rectangle = bar.tabRect(index)
                visible = rectangle.intersected(bar.rect())
                if not visible.isEmpty():
                    for x in range(visible.left() + 2, visible.right() - 1):
                        candidate = QPoint(x, visible.center().y())
                        if bar.childAt(candidate) is None and bar.tabAt(candidate) == index:
                            point = candidate
                            break
                if point is not None:
                    break
                direction = Qt.ArrowType.LeftArrow if rectangle.left() < 0 else Qt.ArrowType.RightArrow
                buttons = [button for button in bar.findChildren(QToolButton)
                           if button.isVisible() and button.isEnabled() and button.arrowType() == direction]
                if not buttons:
                    break
                QTest.mouseClick(buttons[0], Qt.MouseButton.LeftButton)
                wait_for_qt(30)
            if point is None:
                raise RuntimeError(f"Tab is not reachable by visible navigation controls: {label}")
            from cervical_imu_lab.loading_diagnostics import loading_stage

            # Keep diagnostic stacks/draw spans active through first-show and
            # worker settling, not just restoration. No application observer
            # or calculation is invoked by this benchmark-only outer span.
            with loading_stage(f"Benchmark activate {label}", observe=False):
                QTest.mouseClick(bar, Qt.MouseButton.LeftButton, pos=point)
                wait_for_qt(250)
                deadline = perf_counter() + settle_timeout_s
                while any(pending_work(window).values()) and perf_counter() < deadline and not errors:
                    wait_for_qt(50)
            row.update(elapsed_s=perf_counter() - started, pending_after=pending_work(window),
                       selected_exact_widget=window.tabs.currentWidget() is target)
            if errors or not row["selected_exact_widget"] or any(row["pending_after"].values()):
                raise RuntimeError(f"Tab exploration did not settle safely: {label}")
        image = window.grab()
        if not image.save(str(Path(output) / "explored-publication.png")):
            raise RuntimeError("Could not save benchmark screenshot")
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
    finally:
        tick()
        timer.stop()
        timer.deleteLater()
        sys.excepthook = previous_hook
        qInstallMessageHandler(original_message)
        dialog_guard.__exit__(None, None, None)
    after = restored_selections(window)
    after_bindings = {
        "video_sha256": window.video_tracking_tab._video_sha256,
        "model3d_revision": window.model3d_workspace.selected_revision_id(),
        "publication_figure": window.stage14_tab.selected_figure_id,
        "publication_source": window.stage14_tab._aux_ref,
    }
    preserved = {key: after[key] == value for key, value in before.items()}
    preserved.update({key: after_bindings[key] == value for key, value in before_bindings.items()})
    overlay = window.algorithm_tab.video_overlay
    trajectory = window.algorithm_tab.trajectories
    overlay_item = trajectory.model().item(trajectory.findData("video:shared:tracked"))
    overlay_state = {
        "available": overlay.curve is not None,
        "comparison_sha256": (overlay.record or {}).get("comparison_sha256"),
        "status": overlay_item.toolTip() if overlay_item is not None else "Not configured",
    }
    return {
        "success": not errors and not dialogs and all(preserved.values()),
        "elapsed_s": perf_counter() - exercise_started,
        "before_selections": before, "after_selections": after,
        "before_bindings": before_bindings, "after_bindings": after_bindings,
        "preserved": preserved, "steps": steps, "warnings": warnings, "errors": errors, "dialogs": dialogs,
        "event_loop_tick_count": len(gaps), "maximum_event_loop_gap_s": max(gaps, default=0),
        "settle_timeout_s": settle_timeout_s,
        "wait_strategy": "QEventLoop.exec with timer-quit; releases GIL for worker progress",
        "pending_after": pending_work(window),
        "processing_overlay": overlay_state,
        "note": "Offscreen Qt mouse events; not a visual or human responsiveness certification.",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--exercise-ui", action="store_true",
        help="After measured restoration, click read-only workspace tabs and report observations",
    )
    parser.add_argument("--ui-settle-timeout", type=float, default=120.0,
                        help="Bounded seconds to await pending read-only work after each tab click")
    args = parser.parse_args()
    if not 0 < args.ui_settle_timeout <= 600:
        parser.error("--ui-settle-timeout must be greater than zero and at most 600 seconds")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    temporary = output / "temporary"
    temporary.mkdir()
    tempfile.tempdir = str(temporary)
    sys.dont_write_bytecode = True
    os.environ["QT_QPA_PLATFORM"] = "offscreen"

    def allowed(path):
        return isinstance(path, int) or Path(path).resolve().is_relative_to(output)

    def audit(event, values):
        if event == "open":
            path, mode, flags = values
            writing = flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
            if writing and not allowed(path):
                raise PermissionError(f"Benchmark prohibits external write: {path}")
        elif event in ("os.remove", "os.rmdir") and not allowed(values[0]):
            raise PermissionError(f"Benchmark prohibits external removal: {values[0]}")
        elif event in ("os.rename", "os.replace") and not all(allowed(p) for p in values[:2]):
            raise PermissionError("Benchmark prohibits external rename")
        elif event == "os.mkdir" and not allowed(values[0]) and not Path(values[0]).is_dir():
            raise PermissionError(f"Benchmark prohibits external directory creation: {values[0]}")

    sys.addaudithook(audit)
    # Record exactly which checkout was measured without requiring a commit or
    # changing the user's worktree. Benchmark output is not scientific evidence.
    app_root = Path(__file__).resolve().parents[1]
    source_files = sorted((app_root / "src" / "cervical_imu_lab").rglob("*.py"))
    source_files.append(Path(__file__).resolve())
    code_manifest = {
        str(path.relative_to(app_root)).replace("\\", "/"): sha256(path.read_bytes()).hexdigest()
        for path in source_files
    }
    code_bytes = json.dumps(code_manifest, sort_keys=True, indent=2).encode("utf-8")
    (output / "code_manifest.json").write_bytes(code_bytes)
    from PySide6.QtCore import QSettings, QTimer
    from PySide6.QtWidgets import QApplication

    from cervical_imu_lab.core_adapter import CorpusWorkbenchAdapter
    from cervical_imu_lab.loading_diagnostics import loading_event, start_loading_log
    from cervical_imu_lab.persistence.session_store import SessionStore
    from cervical_imu_lab.services.jobs import GenerationJobManager
    from cervical_imu_lab.ui.workbench import WorkbenchWindow

    class ReadOnlyStore(SessionStore):
        def __init__(self, root):
            self.root = Path(root).resolve()

        def set_last_saved_session(self, *_):
            pass

        def _writer(self):
            raise AssertionError("Benchmark must not mutate session library")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("Benchmark must not calculate or save scientific results")

    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(output / "settings"))
    app = QApplication([])
    start_loading_log(output / "logs")
    started = perf_counter()
    adapter = CorpusWorkbenchAdapter(args.repo)
    adapter.compute = forbidden
    # Candidate restoration constructs another job manager. Guard its class,
    # not only the initial shell instance which will be retired on commit.
    GenerationJobManager.submit = forbidden
    window = WorkbenchWindow(adapter, args.repo, session_root=output / "empty-library",
                             interface_settings=QSettings(str(output / "ui.ini"), QSettings.Format.IniFormat),
                             restore_session=False)
    controller = window.sessions
    controller.timer.stop()
    controller.recovery_timer.stop()
    controller.preview_save_timer.stop()
    controller.store = ReadOnlyStore(args.library)
    controller.save = controller.save_recovery = forbidden
    window.show_for_startup()
    shell_seconds = perf_counter() - started
    loading_event("Benchmark shell shown")
    ticks = []
    last_tick = perf_counter()

    def tick():
        nonlocal last_tick
        now = perf_counter()
        gap = now - last_tick
        ticks.append(gap)
        if gap > 0.5:
            loading_event("Benchmark event-loop gap", gap_s=round(gap, 3),
                          interval_start_s=round(last_tick - started, 3),
                          interval_end_s=round(now - started, 3))
        last_tick = now

    timer = QTimer(window)
    timer.setInterval(200)
    timer.timeout.connect(tick)
    timer.start()
    success = controller.open(args.session, startup=True)
    restore_seconds = perf_counter() - started
    app.processEvents()
    # Include a blocked final callback even if Qt has not delivered another tick.
    tick()
    result = {
        "session_id": args.session,
        "revision": controller.record["revision"] if controller.record else None,
        "success": success,
        "shell_seconds": shell_seconds,
        "restore_seconds": restore_seconds,
        "restore_duration_seconds": restore_seconds - shell_seconds,
        "post_event_seconds": perf_counter() - started,
        "event_loop_tick_count": len(ticks),
        "maximum_event_loop_gap_s": max(ticks, default=0),
        "warnings": controller.warnings,
        "restored_selections": restored_selections(window),
        "retained_run_count": len(window._session_all_runs),
        "history_catalogue_count": len(getattr(window, "_session_run_catalogue", None) or {}),
        "history_states": ({key: window._session_run_catalogue.state(key)
                            for key in window._session_run_catalogue}
                           if getattr(window, "_session_run_catalogue", None) is not None else {}),
        "code_manifest_sha256": sha256(code_bytes).hexdigest(),
        "note": "Offscreen; warm filesystem cache; guarded against Python filesystem writes outside output.",
    }
    timer.stop()
    # Preserve the restoration measurement even if later exploration fails.
    (output / "result.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    if args.exercise_ui and success:
        result["ui_exercise"] = exercise_ui(window, output, settle_timeout_s=args.ui_settle_timeout)
        result["all_requested_ready_seconds"] = (
            perf_counter() - started if result["ui_exercise"]["success"] else None)
        result["readiness_scope"] = "Restoration plus explicitly exercised workspace tabs"
    else:
        result["all_requested_ready_seconds"] = None
        result["readiness_scope"] = "Restoration only; on-demand workspace readiness not exercised"
    (output / "result.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    controller.can_close = lambda: True
    result["cleanup"] = close_benchmark_window(window)
    (output / "result.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "warnings"}), flush=True)
    if not result["cleanup"]["closed_safely"]:
        # Only this isolated, write-guarded benchmark process may be terminated.
        # ThreadPoolExecutor atexit can otherwise wait forever for a refused close.
        # Evidence has been persisted; never kill another PID or the user's app.
        os._exit(2)
    return 0 if success and result.get("ui_exercise", {}).get("success", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
