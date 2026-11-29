"""Methods reference selection frozen into the existing study evidence identity."""

from __future__ import annotations

from cervical_imu_lab.persistence.hashing import canonicalize
from cervical_imu_lab.services.methods_video_preparation import VIDEO_REFERENCE_NAME as VIDEO_REFERENCE_NAME


class MethodsVideoReference:
    def set_shared_video_registry(self, registry):
        previous = getattr(self, "_shared_video_registry", None)
        if previous is not None:
            previous.unsubscribe(self._shared_video_reference_updated)
        self._shared_video_registry = registry
        registry.subscribe(self._shared_video_reference_updated)
        self.refresh_video_reference()

    def _reference_loader(self):
        if not hasattr(self, "_video_reference_loader"):
            from .methods_video_preparation import MethodsReferenceLoader

            self._video_reference_loader = MethodsReferenceLoader(self)
        return self._video_reference_loader

    def _shared_video_reference_updated(self):
        self.refresh_video_reference()
        if self.comparison_reference_combo.currentData() == "video_measurement":
            self._invalidate_manifest()

    def _video_reference_inputs(self):
        """O(trials) binding check; no tracking conversion, hashing or large copying."""
        registry = getattr(self, "_shared_video_registry", None)
        source = self.current_parent_source()
        parent = self.current_parent_run()
        if registry is None or source is None or parent is None:
            raise ValueError("Select a saved Processing RUN with shared video measurements")
        trials = self._selected_trial_ids()
        if not trials:
            raise ValueError("Select at least one trial")
        inputs, identities = [], []
        for trial in trials:
            resolved = registry.reference_input(source.run_id, trial)
            dataset, alignment = resolved["dataset"], resolved["alignment"]
            if canonicalize(alignment) != canonicalize(
                source.context.get("trial_video_alignments", {}).get(trial)
            ):
                raise ValueError(f"{trial}: video alignment differs from the frozen RUN; reprocess")
            inputs.append((trial, dataset, alignment))
            identities.append((trial, resolved["binding_sha256"], id(dataset)))
        key = (id(registry), registry.revision, parent, tuple(identities))
        return key, parent, tuple(inputs)

    def _video_reference_trials(self):
        key, parent, inputs = self._video_reference_inputs()
        loader = self._reference_loader()
        loader.request(key, parent, inputs)
        return loader.ready(key)[0]

    def refresh_video_reference(self, *_args):
        if not hasattr(self, "comparison_reference_combo"):
            return
        loader = self._reference_loader()
        if loader.stopped:
            return
        inputs_valid = False
        try:
            key, parent, inputs = self._video_reference_inputs()
            inputs_valid = True
            available = True
            if self.comparison_reference_combo.currentData() != "video_measurement":
                loader.clear()
                reason = "Shared video bindings available; select Video reference to prepare and verify"
            else:
                loader.request(key, parent, inputs)
                if loader.error:
                    raise ValueError(loader.error)
                reason = (
                    "Shared endpoint-link angle measurements ready at the frozen RUN trial times"
                    if loader.result is not None
                    else "Preparing video reference in background…"
                )
        except (ValueError, KeyError, TypeError) as exc:
            reason, available = str(exc), False
            # Keep failed preparation cached for the same input, not a retry loop.
            if not inputs_valid:
                loader.clear()
        self.comparison_reference_combo.model().item(1).setEnabled(available)
        self.comparison_reference_status.setText(reason)
        # Never switch a requested unavailable Video reference back to RUN.

    def _video_reference_snapshot(self):
        if self.comparison_reference_combo.currentData() != "video_measurement":
            return None
        key, parent, inputs = self._video_reference_inputs()
        loader = self._reference_loader()
        loader.request(key, parent, inputs)
        return loader.ready(key)[1]

    def _video_reference_selection_identity(self):
        if self.comparison_reference_combo.currentData() != "video_measurement":
            return None
        registry = getattr(self, "_shared_video_registry", None)
        source = self.current_parent_source()
        bindings = registry.runs.get(source.run_id, {}) if registry is not None and source else {}
        return {trial: bindings.get(trial, {}).get("active") for trial in self._selected_trial_ids()}

    def _comparison_reference_changed(self, *_args):
        self.refresh_video_reference()
        self._invalidate_manifest()
