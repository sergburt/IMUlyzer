"""Processing geometry choices backed by exact workbook or scaled-video snapshots."""

from PySide6.QtCore import QSignalBlocker, Qt, Signal
from PySide6.QtWidgets import QCheckBox, QComboBox, QFormLayout, QLabel, QWidget

from cervical_imu_lab.services.processing_geometry import (
    capture_geometry,
    restore_geometry,
    validate_video_mapping,
)


class GeometrySourceSelector(QComboBox):
    opening = Signal()

    def showPopup(self):  # noqa: N802
        self.opening.emit()
        super().showPopup()


class ProcessingGeometryControls(QWidget):
    changed = Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.adapter = None
        self.video = None
        self._video_provider = None
        self.anchor_editor = None
        self.tracking_library = None
        form = QFormLayout(self)
        form.setContentsMargins(0, 0, 0, 0)
        self.source = GeometrySourceSelector()
        self.source.setObjectName("processingGeometrySource")
        # The provider snapshot, not a loose combo index, restores this choice.
        self.source.setProperty("sessionTransient", True)
        self.source.addItem("Workbook coordinates", "workbook")
        self.source.addItem("Video mapping", "video_holder_geometry")
        self.source.setPlaceholderText("Other saved geometry")
        self.source.model().item(1).setEnabled(False)
        form.addRow("Geometry source", self.source)
        self.tracking_results = GeometrySourceSelector()
        self.tracking_results.setObjectName("processingTrackingResults")
        self.tracking_results.setProperty("sessionTransient", True)
        self.tracking_results.addItem("Not processed.", None)
        form.addRow("Tracking results", self.tracking_results)
        self.tracking_label = form.labelForField(self.tracking_results)
        self.tracking_note = QLabel("")
        self.tracking_note.setWordWrap(True)
        self.tracking_note.setProperty("muted", True)
        form.addRow(self.tracking_note)
        self.tracking_results.hide()
        self.tracking_label.hide()
        self.tracking_note.hide()
        self.allow_fallback = QCheckBox("Allow fallback to workbook coordinates")
        self.allow_fallback.setObjectName("processingAllowWorkbookFallback")
        self.allow_fallback.setProperty("sessionTransient", True)
        self.allow_fallback.hide()
        form.addRow(self.allow_fallback)
        self.fallback_note = QLabel(
            "Use video geometry when all eight holders are valid at the segment's aligned start. "
            "Otherwise use workbook coordinates for the entire segment, including experiments "
            "without tracked video, with the selected workbook anchor. Sources and reasons are saved "
            "per segment. Invalid alignment, identities or scale still require correction.")
        self.fallback_note.setWordWrap(True)
        self.fallback_note.setProperty("muted", True)
        self.fallback_note.hide()
        form.addRow(self.fallback_note)
        self.note = QLabel("")
        self.note.setWordWrap(True)
        self.note.setProperty("muted", True)
        form.addRow(self.note)
        self.displayed = QLabel("")
        self.displayed.setWordWrap(True)
        self.displayed.setProperty("muted", True)
        self.displayed.hide()
        self.displayed.setParent(self)
        self.source.opening.connect(lambda: self.refresh(offer_draft=True))
        self.source.currentIndexChanged.connect(self._selected)
        self.source.activated.connect(self._selected)
        self.allow_fallback.toggled.connect(self._fallback_changed)

    def _fallback_changed(self, checked):
        self.refresh()
        self.changed.emit({"geometry_source": "video mapping", "allow_workbook_fallback": checked})

    def restore_fallback(self, checked):
        with QSignalBlocker(self.allow_fallback):
            self.allow_fallback.setChecked(checked is True)
        self.refresh()

    def bind(self, adapter, video):
        self.adapter, self.video = adapter, video
        self.refresh()

    def bind_tracking_library(self, context, registry, root, *, suspended=False):
        from .processing_tracking_results import ProcessingTrackingResults

        self.tracking_library = ProcessingTrackingResults(self, context, registry, root, suspended=suspended)
        self.video.tracking_library_publisher = self.tracking_library

    def capture_tracking_selection(self):
        return self.tracking_library.capture() if self.tracking_library else {}

    def restore_tracking_selection(self, value):
        if self.tracking_library:
            self.tracking_library.restore(value)

    def refresh(self, *, offer_draft=False):
        getter = getattr(self.adapter, "get_geometry_provider", None)
        self.source.setEnabled(callable(getter))
        if not callable(getter):
            self.note.setText("Geometry source selection is unavailable for this adapter.")
            return
        current = getter()
        video_selected = current.source_kind == "video_holder_geometry"
        self.tracking_results.setVisible(video_selected)
        self.tracking_label.setVisible(video_selected)
        self.tracking_note.setVisible(
            video_selected and self.tracking_library is not None and bool(self.tracking_note.text()))
        self.allow_fallback.setVisible(video_selected)
        self.fallback_note.setVisible(video_selected and self.allow_fallback.isChecked())
        if self.anchor_editor is not None:
            self.anchor_editor.setEnabled(True)
            self.anchor_editor.setToolTip(
                "Video uses the aligned trial-start pose; this anchor applies to workbook fallback."
                if current.source_kind == "video_holder_geometry" else
                "Workbook geometry uses the selected trial anchor.")
        reason = "Map all eight holders with verified metric scale, then track the trial starts in Video."
        if current.source_kind == "video_holder_geometry":
            try:
                self._video_provider = validate_video_mapping(current)
            except (TypeError, ValueError) as exc:
                reason = str(exc)
        if offer_draft and self.video is not None:
            try:
                self._video_provider = validate_video_mapping(self.video.video_geometry_provider())
            except (AttributeError, TypeError, ValueError) as exc:
                if (current.source_kind != "video_holder_geometry" or
                        current.describe().get("source_video_sha256") ==
                        getattr(self.video, "_video_sha256", None)):
                    self._video_provider = None
                reason = str(exc)
        selected_provider = self.tracking_library.provider() if self.tracking_library else None
        if selected_provider is not None:
            self._video_provider = selected_provider
        available = self._video_provider is not None
        self.source.model().item(1).setEnabled(available)
        self.source.setItemData(1, "Measured-holder metric scale; not camera-calibrated ground truth."
                                if available else reason, Qt.ItemDataRole.ToolTipRole)
        with QSignalBlocker(self.source):
            self.source.setCurrentIndex(self.source.findData(current.source_kind))
        mixed = current.source_kind == "video_holder_geometry"
        policy_note = ("All eight holders must be valid at each aligned Segment start; workbook fallback is off."
                       if not self.allow_fallback.isChecked() else "")
        self.note.setText(f"Video mapping unavailable: {reason}" if not available else
                          policy_note if mixed else "")
        self.note.setToolTip(reason if not available else "")
        self.note.setVisible(not available or (mixed and bool(policy_note)))

    def set_result(self, result):
        kind = result.diagnostics.get("model_source") if result is not None else None
        names = {"workbook": "Workbook coordinates", "video_holder_geometry": "Video mapping",
                 "mixed": "Video mapping + workbook fallback (per trial)"}
        if kind is not None:
            self.displayed.setText(f"Displayed RUN geometry: {names.get(kind, kind)}")
            self.displayed.setToolTip(f"RUN: {result.run_id}\nSource hashes: {dict(result.source_hashes)}")

    def _selected(self, index):
        if self.adapter is None or index < 0:
            return
        try:
            current = self.adapter.get_geometry_provider()
            if self.source.itemData(index) == "workbook":
                if current.source_kind == "workbook":
                    return
                self.adapter.reset_geometry_provider()
            else:
                if self._video_provider is None:
                    raise ValueError("No scale-calibrated video mapping is available")
                if current.cache_identity == self._video_provider.cache_identity:
                    return
                self.adapter.set_geometry_provider(validate_video_mapping(self._video_provider))
            self.changed.emit(self.adapter.current_geometry_metadata())
            self.refresh()
        except (OSError, TypeError, ValueError) as exc:
            self.refresh()
            self.note.setText(f"Geometry source not changed: {exc}")

    def request_snapshot(self):
        getter = getattr(self.adapter, "get_geometry_provider", None)
        if not callable(getter):
            return None
        provider = getter()
        if provider.source_kind == "video_holder_geometry":
            selected_provider = self.tracking_library.provider() if self.tracking_library else None
            if selected_provider is not None:
                provider = selected_provider
            elif self.tracking_library is None and self.video is not None and (
                    not hasattr(self.video, "_reader") or self.video._reader is not None):
                try:
                    provider = self.video.video_geometry_provider()
                except (TypeError, ValueError):
                    if provider.describe().get("source_video_sha256") == getattr(
                            self.video, "_video_sha256", None):
                        raise  # A changed mapping is not an untracked experiment.
                    # Keep the selected seed when viewing another, unmapped experiment.
            validate_video_mapping(provider)
            if provider.describe().get("initialization_policy") != "tracked_at_aligned_segment_start":
                from dataclasses import replace

                from cervical_imu_lab.persistence.hashing import hash_object

                provider = restore_geometry(capture_geometry(provider))
                provider = replace(provider, metadata={**provider.describe(),
                    "initialization_policy": "tracked_at_aligned_segment_start"},
                    cache_identity=hash_object({"source": provider.cache_identity,
                                                "policy": "tracked_at_aligned_segment_start"}))
        return capture_geometry(provider)

    def request_datasets(self):
        """Capture the current measured revision per video, independent of displayed RUN."""
        from copy import deepcopy

        if self.tracking_library is not None:
            control = getattr(self.video, "allow_yellow_predictions", None)
            return self.tracking_library.datasets(draft=bool(control is not None and control.isChecked()))

        registry = getattr(self.video, "shared_video_registry", None)
        if registry is None:
            return {}
        if self.video._tracking_result is not None:
            from .shared_video_controller import geometry_snapshot, refresh_shared_measurements
            from cervical_imu_lab.video.geometry_policy import mapping_matches

            # Inspect the selected result itself before consulting registry caches:
            # absent provenance must never borrow an earlier result's mapping.
            metadata = self.video._tracking_result.metadata
            saved = metadata.get("offline_workbench_run", {}).get(
                "shared_initial_geometry", metadata.get("shared_initial_geometry")
            )
            if not mapping_matches(saved, geometry_snapshot(self.video), metadata):
                raise ValueError("Video mapping/scale changed or provenance missing after tracking; "
                                 "retrack before using video geometry")

            refresh_shared_measurements(self.video)
        latest = {video: registry.datasets[key] for video, key in registry.current_datasets.items()}
        from .video_tracking_history import is_current

        compatible = is_current(self.video)
        if ((self.video.backend_combo.currentData() or {}).get("id") == "tapnext"
                and not compatible):
            # Keep historical registry evidence but do not substitute the other
            # mode (or an outdated revision) into a new Processing RUN.
            latest.pop(self.video._video_sha256, None)
        cached = getattr(self.video, "_shared_dataset_cache", None)
        if self.video._tracking_result is not None and cached and compatible:
            latest[cached["video_identity"]["sha256"]] = cached
        current = latest.get(self.video._video_sha256)
        if current is not None:
            from .shared_video_controller import geometry_snapshot

            from cervical_imu_lab.video.geometry_policy import mapping_matches

            if not mapping_matches(current.get("initial_geometry"), geometry_snapshot(self.video),
                                   current["tracking"].get("metadata", {})):
                raise ValueError("Video mapping/scale changed after tracking; "
                                 "retrack before using video geometry")
        from cervical_imu_lab.video.measurement_dataset import with_draft_predictions

        control = getattr(self.video, "allow_yellow_predictions", None)
        enabled = bool(control is not None and control.isChecked())
        # The policy belongs to the new RUN, including experiments not currently open.
        normalized = [with_draft_predictions(item, enabled=enabled) for item in latest.values()]
        return {item["dataset_sha256"]: deepcopy(item) for item in normalized}

    def capture_available(self):
        return capture_geometry(self._video_provider) if self._video_provider is not None else None

    def restore_available(self, snapshot):
        self._video_provider = (
            validate_video_mapping(restore_geometry(snapshot)) if snapshot is not None else None
        )
        self.refresh()
