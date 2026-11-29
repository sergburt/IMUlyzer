"""Bounded runtime budgets, owned worker shutdown and non-masking spool cleanup."""

from contextlib import contextmanager
import logging
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time


def runtime_budget(manifest, request):
    base = float(manifest.model_options.get("timeout_s", 3600.0))
    if not math.isfinite(base) or base <= 0:
        raise ValueError("neural runtime timeout must be positive finite seconds")
    baseline_frames = request.frame_shape[0]
    work_frames, passes = baseline_frames, 1
    if request.tapnext_corrections is not None:
        from .tapnext_corrections import correction_schedule, validate_correction_payload

        validate_correction_payload(request.tapnext_corrections, request.backend_id,
                                    request.frame_indices, request.frame_shape[1:3])
        schedule = correction_schedule(request.tapnext_corrections, request.frame_indices)
        work_frames += sum(len(row["sequence_indices"]) for row in schedule)
        passes += len(schedule)
    seconds = float(manifest.model_options.get("total_timeout_s", base * work_frames / baseline_frames))
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("neural total runtime timeout must be positive finite seconds")
    return {"policy": "scheduled_frame_work_v1", "base_timeout_s": base,
            "timeout_s": seconds, "baseline_frames": baseline_frames,
            "scheduled_frame_evaluations": work_frames, "scheduled_passes": passes,
            "explicit_total_override": "total_timeout_s" in manifest.model_options}


def stop_worker_tree(process):
    """Stop only the tree we launched, including Windows venv launcher children."""
    if process.poll() is not None:
        return
    if os.name == "nt":
        # Kill the tree before its launcher disappears, so descendants remain discoverable.
        result = subprocess.run(
            [str(Path(os.environ["SystemRoot"]) / "System32" / "taskkill.exe"),
             "/PID", str(process.pid), "/T", "/F"],
            capture_output=True, timeout=15, creationflags=subprocess.CREATE_NO_WINDOW,
        )
        if result.returncode and process.poll() is None:
            raise RuntimeError(f"Could not stop neural worker tree {process.pid}: "
                               f"{result.stderr.decode(errors='replace')[-1000:]}")
    else:
        # The launcher creates a private session/process group for this request.
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    process.wait(timeout=5)


def diagnostic_tail(stream, limit=4000):
    stream.flush()
    stream.seek(0, os.SEEK_END)
    stream.seek(max(0, stream.tell() - limit))
    return stream.read().decode("utf-8", errors="replace").strip()


def cleanup_spool(path):
    """Retry short-lived Windows handle-release/AV races; never touch another spool."""
    for attempt in range(6):
        try:
            shutil.rmtree(path)
            return
        except FileNotFoundError:
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(.1 * (attempt + 1))


@contextmanager
def frame_spool(backend_id):
    # Own just this newly created directory; no broad temp cleanup or user-file deletion.
    path = Path(tempfile.mkdtemp(prefix=f"cervical_imu_{backend_id}_"))
    original = None
    try:
        yield path
    except BaseException as exc:
        original = exc
        raise
    finally:
        try:
            cleanup_spool(path)
        except OSError as exc:
            note = f"Temporary tracking files retained at {path}; cleanup failed: {exc}"
            if original is not None:
                original.add_note(note)
            else:
                # Warning filters must not turn a completed measurement into a failure.
                logging.getLogger(__name__).warning(note)
