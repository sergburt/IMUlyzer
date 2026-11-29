"""Display the same RUN-bound video measurements used by Analysis and Video."""

from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import replace
from threading import Event
from types import SimpleNamespace

import numpy as np
from PySide6.QtCore import QTimer

from cervical_imu_lab.services.analysis_selection import result_semantic_sha256
from cervical_imu_lab.services.estimator_branches import branch_result, primary_branch_id
from cervical_imu_lab.services.preview_snapshot import (
    checkpoint,
    verification_scope,
    verified_preview_snapshot,
)
from cervical_imu_lab.services.session_verification import (
    fork_verification_receipts,
    session_verification_scope,
)
from cervical_imu_lab.services.shared_video_registry import SharedVideoRegistry
from cervical_imu_lab.services.processing_video_evidence import (
    frozen_video_reference as _frozen_video_reference,
    has_frozen_video,
)

VIDEO_TRAJECTORY = "video:shared:tracked"
_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="processing-video-overlay")


class _RunSnapshot:
    """Worker-owned snapshot, retained only for the currently installed result.

    Never cache a hash against the mutable RunResult supplied by a caller. A new
    set_result installation (even of the same object) starts a new snapshot.
    """

    def __init__(self, run, receipts=None):
        self.source = run
        self.cancel = Event()
        self.result = None
        self.digest = None
        self.verification = (receipts or fork_verification_receipts()).fork_receipts(cancel=self.cancel)

    def prepare(self, registry, trial, restoring):
        # This ordinary executor does not inherit the loading context. Give it
        # its own cancellable cooperative encoder and content-checked receipts;
        # never retain a load dialog/dispatcher or trust a RUN object's identity.
        with session_verification_scope(self.verification):
            if has_frozen_video(self.source) or trial not in registry.runs.get(self.source.run_id, {}):
                # An opened preview may never have been selected by Video.
                # Resolve only its own frozen evidence in this private worker;
                # do not publish a new binding or modify saved comparisons.
                return self._prepare(registry, trial, False, frozen=True)
            if restoring:
                return self._prepare_saved(registry, trial)
            return self._prepare(registry, trial, restoring)

    def _prepare_saved(self, registry, trial):
        """Hydrate an exact saved curve without cloning all scientific RUN data.

        A read-only registry lookup consumes only RUN identity and branch ID.
        The curve additionally requires the selected branch's native clock.
        Verify the complete original RUN before and after capturing those inputs;
        neither object identity nor a retained receipt alone proves unchanged data.
        """
        from cervical_imu_lab.video.shared_comparison import validate_comparison

        self.verification.checkpoint()
        before = result_semantic_sha256(self.source)
        primary = primary_branch_id(self.source)
        clock = _saved_trial_clock(branch_result(self.source, primary), trial)
        self.verification.checkpoint()
        record = registry.compare(self.source, trial, branch_id=primary,
                                  run_sha256=before, allow_calculation=False)
        validate_comparison(record)
        self.verification.checkpoint()
        try:
            curve = _record_curve(clock, trial, record)
            reason = "Shared RUN-bound video trajectory; missing observations remain gaps. Display only."
        except (KeyError, ValueError) as exc:
            curve, reason = None, str(exc)
        after = result_semantic_sha256(self.source)
        if before != after:
            raise ValueError("Processing RUN changed while restoring its saved video overlay")
        self.verification.checkpoint()
        self.digest = before
        return (record, curve, reason), {}

    def _prepare(self, registry, trial, restoring, *, frozen=False):
        if self.result is None:
            with verified_preview_snapshot(self.source, self.cancel) as snapshot:
                digest = result_semantic_sha256(snapshot)
                checkpoint()
                self.result, self.digest = snapshot, digest
        with verification_scope(self.cancel):
            checkpoint()
            previous = set(registry.comparisons)
            primary = primary_branch_id(self.result)
            branch = branch_result(self.result, primary)
            # The shared comparison serializer owns ordinary JSON alignment
            # containers. Thaw only this small record, never the large RUN.
            from cervical_imu_lab.video.measurement_dataset import json_safe

            branch = replace(branch, context={**branch.context, "trial_video_alignments":
                json_safe(branch.context.get("trial_video_alignments", {}))})
            if frozen:
                dataset, alignment = _frozen_video_reference(branch, trial)
                # Never consult current_datasets or an external Tracking Library.
                registry = SharedVideoRegistry()
                registry.bind(branch.run_id, trial, json_safe(dataset), json_safe(alignment))
            record = registry.compare(branch, trial, branch_id=primary,
                                      run_sha256=self.digest, allow_calculation=not restoring)
            checkpoint()
            try:
                curve = _record_curve(branch, trial, record)
                reason = "Shared RUN-bound video trajectory; missing observations remain gaps. Display only."
                if frozen:
                    reason = ("Video trajectory from this result's frozen tracking and alignment; "
                              "missing observations remain gaps. Display only; no tracking/IMU rerun.")
            except (KeyError, ValueError) as exc:
                curve, reason = None, str(exc)
            checkpoint()
            return (record, curve, reason), {} if frozen else {
                key: value for key, value in registry.comparisons.items() if key not in previous
            }


def _saved_trial_clock(branch, trial):
    """Detach only the native trial clock; keep no alias to editable RUN arrays."""
    native = branch.arrays.get(f"trial_native_time::{trial}")
    if native is None and str(branch.diagnostics.get("active_trial", "")) == trial:
        native = branch.time_s
    if native is not None:
        values = np.asarray(native)
        if values.dtype.hasobject:
            raise ValueError("Object-valued Processing clocks are unavailable")
        native = np.frombuffer(values.tobytes(order="C"), dtype=values.dtype).reshape(values.shape)
    return SimpleNamespace(arrays={f"trial_native_time::{trial}": native},
                           diagnostics={}, time_s=None)


def _record_curve(branch, trial, record):
    spatial = record.get("spatial", {})
    if spatial.get("available") is False:
        raise ValueError(spatial.get("reason") or record.get("reason"))
    time = np.asarray(spatial.get("imu_time_s", []), float)
    points = np.asarray(spatial.get("video_positions_mm", []), float)
    if points.ndim != 3 or not len(time) or len(time) != len(points):
        raise ValueError(record.get("reason") or "Aligned video positions are unavailable.")
    if not np.isfinite(points).any():
        raise ValueError("Aligned video positions are missing for this trial.")
    native = branch.arrays.get(f"trial_native_time::{trial}")
    if native is None and str(branch.diagnostics.get("active_trial", "")) == trial:
        native = branch.time_s
    if (native is None or len(native) != len(time)
            or not np.allclose(native - native[0], time, rtol=0, atol=1e-9)):
        raise ValueError("Shared video observations do not match the Processing trial clock.")
    return native, points


class ProcessingVideoOverlay:
    def __init__(self, tab):
        self.tab = tab
        self.registry = None
        self.key = None
        self.curve = None
        self.sensor_ids = ()
        self.record = None
        self._snapshot = None
        self._future = None
        self._pending = None
        self._cache = {}
        self._stopped = False
        self._generation = 0
        self._restore_deferred = False
        self._restore_source = None
        self._restore_bindings = {}
        self._verification_receipts = None
        self._timer = QTimer(tab)
        self._timer.setInterval(20)
        self._timer.timeout.connect(self._poll)
        tab.destroyed.connect(self.shutdown)

    def shutdown(self, *_):
        self._stopped = True
        self.key = None
        if self._snapshot is not None:
            self._snapshot.cancel.set()
        if self._future is not None:
            self._future.cancel()
        self._pending = None

    def reset_result(self):
        self.shutdown()
        self._stopped = False
        self._generation += 1
        self._snapshot = None
        self._cache.clear()
        self.key = None
        self._restore_deferred = False
        self._restore_source = None
        self._restore_bindings = {}
        self._verification_receipts = None

    def activate(self):
        """Display saved curves or derive an overlay from the result's frozen inputs."""
        if self._stopped:
            return
        if getattr(self.tab.window(), "_session_restoring", False):
            self.refresh()
            return
        if self._restore_deferred:
            self._restore_deferred = False
        self.refresh()

    def retain_restored_verification(self):
        """Called at a settled restore boundary, never from pumped Qt callbacks."""
        if self._restore_deferred:
            self._verification_receipts = fork_verification_receipts()

    def bind(self, registry):
        self.registry = registry
        registry.subscribe(self.changed)
        self.changed()

    def changed(self):
        if self._stopped:
            return
        if self.record is None and self._future is None:
            self._cache.pop(self.key, None)
            self.key = None  # A formerly unavailable comparison may now exist.
        self.refresh()
        self.tab._refresh_chain_view_range()
        self.tab._update_frame(self.tab.clock.time)

    def refresh(self):
        if self._stopped:
            return
        run = self.tab.result
        trial = self.tab.active_trial_id()
        restoring = getattr(self.tab.window(), "_session_restoring", False)
        if restoring:
            # Registry restore/replay and trial widget changes may call refresh
            # repeatedly while Qt is pumped. Do not start an unrelated snapshot
            # worker or scientific hash, even when a saved comparison exists.
            self._restore_deferred = True
            self._restore_source = run
            self._restore_bindings = {
                name: entry.get("active")
                for name, entry in (self.registry.runs.get(run.run_id, {})
                                   if run is not None and self.registry is not None else {}).items()
            }
            self._status("Saved video overlay will load when Processing is opened.")
            return
        if self._restore_deferred:
            return
        binding = (self.registry.runs.get(run.run_id, {}).get(trial, {}).get("active")
                   if run is not None and self.registry is not None else None)
        # Cheap eligibility only; source identity and arrays are checked off-thread.
        # An explicitly invalidated binding must not be resurrected by fallback.
        frozen = bool(run is not None and self.registry is not None
                      and trial not in self.registry.runs.get(run.run_id, {})
                      and run.context.get("trial_video_alignments", {}).get(trial)
                      and run.context.get("processing_video_datasets"))
        if self._snapshot is not None and self._snapshot.source is not run:
            self.reset_result()
        if self._snapshot is None and run is not None:
            self._snapshot = _RunSnapshot(run, self._verification_receipts)
        read_only = (run is self._restore_source
                     and binding == self._restore_bindings.get(trial))
        key = (self._generation, id(self.registry), trial, binding, frozen, read_only)
        if key == self.key:
            return
        self.key = key
        self.curve = self.record = None
        self.sensor_ids = ()
        self._pending = None
        reason = "A compatible RUN-bound tracked video measurement is required."
        if binding is not None or frozen:
            if key in self._cache:
                self._apply(self._cache[key])
                return
            # Evidence revisions are registry-owned and append-only. Detach the
            # small indices here; copy/validate large evidence only in the worker.
            registry = SharedVideoRegistry()
            if binding is not None:
                entry = self.registry.runs[run.run_id][trial]
                registry.runs = {run.run_id: {trial: {"active": binding,
                                                    "revisions": list(entry["revisions"])}}}
            registry.datasets = dict(self.registry.datasets)
            registry.comparisons = dict(self.registry.comparisons)
            self._pending = (key, self._snapshot, registry, trial, read_only)
            reason = "Preparing shared video overlay in background; IMU traces remain available."
            self._start_pending()
        self._status(reason)

    def _status(self, reason):
        item = self.tab.trajectories.model().item(self.tab.trajectories.findData(VIDEO_TRAJECTORY))
        item.setEnabled(self.curve is not None)
        item.setToolTip(reason)
        self.tab.trajectories._update_summary()

    def _start_pending(self):
        if self._future is not None or self._pending is None:
            return
        key, snapshot, registry, trial, restoring = self._pending
        self._pending = None
        self._job_key = key
        self._future = _EXECUTOR.submit(snapshot.prepare, registry, trial, restoring)
        self._timer.start()

    def _poll(self):
        if self._stopped:
            self._timer.stop()
            return
        if getattr(self.tab.window(), "_session_restoring", False):
            return  # A pre-existing workspace job must not publish during Open.
        if self._future is None or not self._future.done():
            return
        future, key = self._future, self._job_key
        self._future = None
        self._timer.stop()
        # Also cover bindings changed without a notification during batch edits.
        self.refresh()
        try:
            output = future.result()
        except CancelledError:
            pass
        except Exception as exc:
            if key == self.key:
                self._pending = None
                self._status(f"Video overlay unavailable: {exc}")
        else:
            # Never attach an old trial/RUN/alignment response to the new view.
            if key == self.key:
                self._pending = None
                self._cache[key] = output[0]
                # Restore is read-only. New comparisons belong to this exact RUN.
                if not key[-1]:
                    for identity, record in output[1].items():
                        self.registry.comparisons.setdefault(identity, record)
                self._apply(output[0])
                self.tab._refresh_chain_view_range()
                self.tab._update_frame(self.tab.clock.time)
        self._start_pending()

    def _apply(self, output):
        record, self.curve, reason = output
        self.record = record if self.curve is not None else None
        self.sensor_ids = tuple(record["spatial"]["sensor_ids"]) if self.curve is not None else ()
        self._status(reason)

    def frame(self, time_s):
        if self.curve is None:
            return None
        times, points = self.curve
        if not times[0] <= time_s <= times[-1]:
            return None
        return points[min(int(np.searchsorted(times, time_s)), len(times) - 1)]
