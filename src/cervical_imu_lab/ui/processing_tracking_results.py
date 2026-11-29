"""Asynchronous catalog and explicit per-video Processing revision choices."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import partial
from pathlib import Path

from PySide6.QtCore import QObject, QSignalBlocker, QTimer

from cervical_imu_lab.services.processing_geometry import restore_geometry
from cervical_imu_lab.services.tracking_chronology import revision_sort_key
from cervical_imu_lab.services.tracking_labels import tracking_result_label
from cervical_imu_lab.services.tracking_library import TrackingLibrary, validate_selections
from cervical_imu_lab.video.measurement_dataset import with_draft_predictions


def _index_history_result(library, result, identity, geometry):
    """Worker payload contains data/service only, never a Qt owner or callback."""
    from cervical_imu_lab.video.measurement_dataset import dataset_from_tracking

    return library.add(dataset_from_tracking(result, identity, initial_geometry=geometry))


class ProcessingTrackingResults(QObject):
    def __init__(self, controls, context, registry, root, *, suspended=False):
        super().__init__(controls)
        self.controls, self.context, self.registry = controls, context, registry
        self.library = TrackingLibrary(root)
        self.selections = {}
        self._automatic_selections = {}
        self.rows = {}
        self.loaded = {}
        self.identities = {}
        self._source_stamps = {}
        self.error = ""
        self._indexed = set()
        self._indexed_results = set()
        self._pending = {}
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tracking-library")
        self._closed = False
        self._suspended = suspended
        self._timer = QTimer(self)
        self._timer.setInterval(150)
        self._timer.timeout.connect(self._poll)
        registry.subscribe_datasets(self.index)
        controls.tracking_results.opening.connect(self.refresh)
        controls.tracking_results.activated.connect(self.choose)
        context.alignmentChanged.connect(self.refresh)
        for dataset in registry.datasets.values():
            self.index(dataset)
        self.refresh()

    def set_suspended(self, suspended):
        """Gate external library adoption until the exact session registry exists."""
        self._suspended = bool(suspended)
        if not self._suspended and not self._closed:
            for dataset in self.registry.datasets.values():
                self.index(dataset)
            self.refresh()

    def _submit(self, key, operation, accept):
        if self._closed or self._suspended or key in self._pending:
            return
        self._pending[key] = (self._executor.submit(operation), accept)
        self._timer.start()

    def index(self, dataset):
        if self._closed or self._suspended:
            return
        key = dataset["dataset_sha256"]
        if key in self._indexed:
            return
        self._indexed.add(key)

        # Registry datasets are append-only owned values, not live editing state.
        def accept(row):
            self.rows[row["dataset_sha256"]] = row
            self._resolve()

        self._submit(("index", key), partial(self.library.add, dataset), accept)

    def index_history(self, tab):
        """Adopt saved histories using their own worker-frozen mapping, never current edits."""
        from cervical_imu_lab.persistence.video_history import TrackingHistoryDescriptor
        from cervical_imu_lab.video.trial_alignment import timeline_identity

        if self._closed or self._suspended or not tab._video_sha256 or not len(tab._timestamps):
            return
        identity = {
            "sha256": tab._video_sha256,
            "path": str(tab._video_path),
            "timestamps_s": tab._timestamps.tolist(),
            "timeline": timeline_identity(tab._timestamps),
        }
        candidates = [
            tab._tracking_result,
            *tab._tracking_results_by_backend.values(),
            *tab._tapnext_result_revisions,
            *(r for rows in tab._tapnext_mode_history.values() for r in rows),
        ]
        registered = {
            (
                item["video_identity"]["sha256"],
                item["tracking"].get("metadata", {}).get("tracking_revision", {}).get("id"),
            )
            for item in self.registry.datasets.values()
        }
        for result in candidates:
            if result is None or isinstance(result, TrackingHistoryDescriptor):
                continue
            revision = result.metadata.get("tracking_revision", {}).get("id")
            key = (identity["sha256"], revision or id(result))
            if key in self._indexed_results or (revision and key in registered):
                continue
            self._indexed_results.add(key)
            geometry = result.metadata.get("offline_workbench_run", {}).get(
                "shared_initial_geometry", result.metadata.get("shared_initial_geometry")
            )

            operation = partial(_index_history_result, self.library, result, identity, geometry)

            def accept(row):
                self.rows[row["dataset_sha256"]] = row
                self._resolve()

            self._submit(("index", key), operation, accept)

    def _poll(self):
        if self._closed or self._suspended:
            return
        for key, (future, accept) in tuple(self._pending.items()):
            if not future.done():
                continue
            del self._pending[key]
            try:
                accept(future.result())
            except Exception as exc:
                self.error = f"Tracking results: {exc}"
                if key[0] == "index":
                    self._indexed.discard(key[1])
            self._render()
        if not self._pending:
            self._timer.stop()

    def _paths(self):
        paths = set(getattr(self.context, "_video_sources", {}).values())
        active = getattr(self.context, "_video_path", None)
        if active:
            paths.add(str(active))
        return {str(Path(path).resolve()).casefold(): str(path) for path in paths if path}

    def active_video(self):
        path = getattr(self.context, "_video_path", None)
        identity = self.identities.get(str(Path(path).resolve()).casefold()) if path else None
        return identity.get("sha256") if identity else None

    @staticmethod
    def _stamp(path):
        try:
            stat = Path(path).stat()
            return stat.st_size, stat.st_mtime_ns
        except OSError:
            return None

    def refresh(self, *_):
        if self._closed or self._suspended:
            return
        from cervical_imu_lab.video.trial_alignment import inspect_video

        for key, path in self._paths().items():
            stamp = self._stamp(path)
            if key in self.identities and self._source_stamps.get(key) != stamp:
                del self.identities[key]
            if key not in self.identities:

                def accept(identity, path_key=key, source_path=path, expected_stamp=stamp):
                    if self._stamp(source_path) != expected_stamp:
                        raise ValueError(
                            "Linked video changed while checking its identity; refresh Tracking results."
                        )
                    if not identity.get("sha256") or not identity.get("timeline"):
                        raise ValueError(f"Cannot verify linked video: {identity.get('error', path_key)}")
                    self.identities[path_key] = identity
                    self._source_stamps[path_key] = expected_stamp
                    self._resolve()

                self._submit(("identity", key), lambda p=path: inspect_video(p), accept)

        def accept_catalog(result):
            rows, errors = result
            self.rows.update({row["dataset_sha256"]: row for row in rows})
            if errors:
                self.error = "Tracking library: " + "; ".join(errors)
            self._resolve()

        self._submit(("catalog", ""), self.library.list, accept_catalog)
        self._render()

    def _compatible(self, row, identity):
        return (
            row["geometry"] is not None
            and row["video_identity"]["sha256"] == identity["sha256"]
            and row["video_identity"].get("timeline") == identity["timeline"]
        )

    def _resolve(self):
        if self._closed or self._suspended:
            return
        for path in self._paths():
            identity = self.identities.get(path)
            if identity is None:
                continue
            video = identity["sha256"]
            if (video not in self.selections
                    or self.selections[video] == self._automatic_selections.get(video)):
                rows = [r for r in self.rows.values() if self._compatible(r, identity)]
                rows.sort(key=revision_sort_key, reverse=True)
                # Wait until indexing this batch completes before choosing its newest result.
                if rows and not any(k[0] in {"index", "catalog"} for k in self._pending):
                    self.selections[video] = rows[0]["dataset_sha256"]
                    self._automatic_selections[video] = self.selections[video]
            key = self.selections.get(video)
            if key in self.loaded and key not in self.registry.datasets:
                self._indexed.add(key)
                self.registry._adopt_verified_dataset(self.loaded[key])
            if key and key not in self.loaded:

                def accept(dataset, selected_key=key, source=video):
                    self.loaded[selected_key] = dataset
                    # Include chosen evidence in portable full sessions, never rebind RUNs.
                    if self.selections.get(source) == selected_key:
                        self._indexed.add(selected_key)
                        self.registry._adopt_verified_dataset(dataset)
                        self.loaded[selected_key] = self.registry.datasets[selected_key]
                        self.controls.refresh()

                self._submit(("load", key), partial(self.library.load, key, video), accept)
        self._render()
        self.controls.refresh()

    def _render(self):
        combo = self.controls.tracking_results
        video = self.active_video()
        selected = self.selections.get(video)
        identity = next((item for item in self.identities.values() if item["sha256"] == video), None)
        rows = [r for r in self.rows.values() if r["video_identity"]["sha256"] == video]
        rows.sort(key=revision_sort_key, reverse=True)
        status = self.error or (
            "Loading selected tracking evidence…"
            if selected and selected not in self.loaded
            else ""
        )
        self.controls.tracking_note.setText(status)
        self.controls.tracking_note.setVisible(bool(status) and not combo.isHidden())
        combo.setToolTip("Frozen revision; aligned trial-start coverage is checked per segment.")
        presentation = (
            video,
            selected,
            tuple(row["descriptor_sha256"] for row in rows),
            identity.get("timeline") if identity else None,
            bool(self._pending) if not rows else False,
        )
        if presentation == getattr(self, "_presentation", None):
            return  # Background refresh must not close an unchanged open selector.
        self._presentation = presentation
        with QSignalBlocker(combo):
            combo.clear()
            if not rows:
                combo.addItem("Loading tracking results…" if self._pending else "Not processed.", None)
            for row in rows:
                label = tracking_result_label(row["backend"], row["mode"], row)
                compatible = identity is not None and self._compatible(row, identity)
                if not compatible:
                    label += " · Unavailable"
                combo.addItem(label, row["dataset_sha256"])
                combo.model().item(combo.count() - 1).setEnabled(compatible)
                combo.model().item(combo.count() - 1).setToolTip(
                    f"Backend: {row['backend']}\nRevision: {row['revision_id']}\n"
                    f"Dataset: {row['dataset_sha256']}\n"
                    f"Video interval: {row['start_s']:g}–{row['end_s']:g} s\n"
                    + (
                        row["unavailable_reason"]
                        or (
                            "Video timeline differs from the linked source."
                            if not compatible
                            else "Frozen mapping and settings. Trial-start coverage checked per RUN."
                        )
                    )
                )
            if selected and combo.findData(selected) < 0:
                combo.addItem(f"Saved revision unavailable · {selected[:12]}", selected)
            combo.setCurrentIndex(max(0, combo.findData(selected)))

    def choose(self, index):
        key = self.controls.tracking_results.itemData(index)
        video = self.active_video()
        if not key or not video:
            return
        self.error = ""
        self.selections[video] = key
        self._automatic_selections.pop(video, None)
        self._resolve()
        self.controls.changed.emit({"tracking_dataset_sha256": key, "requires_new_run": True})

    def provider(self):
        key = self.selections.get(self.active_video())
        row = self.rows.get(key)
        return restore_geometry(row["geometry"]) if row and row["geometry"] else None

    def capture(self):
        return dict(self.selections)

    def restore(self, value):
        self.selections = validate_selections(value or {})
        self._automatic_selections.clear()
        self.error = ""
        self.refresh()

    def datasets(self, *, draft):
        selected = []
        for path, source in self._paths().items():
            identity = self.identities.get(path)
            if identity is None:
                raise ValueError("Linked video identity is not ready; wait for Tracking results to load.")
            if self._stamp(source) != self._source_stamps.get(path):
                raise ValueError("Linked video changed; refresh Tracking results before processing.")
            key = self.selections.get(identity["sha256"])
            if key is None:
                if self.error:
                    raise ValueError(self.error)
                if self._pending:
                    raise ValueError("Tracking library is loading; retry Preview when it finishes.")
                continue  # Existing explicit workbook-fallback policy handles untracked experiments.
            dataset = self.loaded.get(key)
            if dataset is None:
                raise ValueError(
                    "Selected tracking revision is unavailable or loading; review Tracking results."
                )
            if dataset["video_identity"].get("timeline") != identity["timeline"]:
                raise ValueError("Selected tracking revision has an incompatible video timeline")
            selected.append(with_draft_predictions(dataset, enabled=draft))
        return {row["dataset_sha256"]: deepcopy(row) for row in selected}

    def shutdown(self):
        if self._closed:
            return
        self._closed = True
        self._timer.stop()
        self.registry.unsubscribe_datasets(self.index)
        for future, _accept in self._pending.values():
            future.cancel()
        self._pending.clear()  # Drop UI accept closures on the GUI thread, not in workers.
        self._executor.shutdown(wait=False, cancel_futures=True)
