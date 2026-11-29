"""Parent RUN ownership for Methods; immutable studies are never relabelled."""

import json
from collections.abc import Mapping

from cervical_imu_lab.estimation.comparison_specs import EvidenceDigest, EvidenceSnapshot
from cervical_imu_lab.persistence.hashing import canonicalize
from cervical_imu_lab.services.comparison_registry import comparison_execution_key

from .style import muted_label


class MethodsRunBinding:
    def bind_parent_run(self, provider):
        self._parent_run_provider = provider
        self._parent_run = None
        self.sync_parent_run(force=True)

    def current_parent_run(self):
        provider = getattr(self, "_parent_run_provider", None)
        reference = provider() if provider else None
        source = self.current_parent_source()
        if source is None or reference is None:
            return reference
        provider_source = self._parent_source_provider()
        if not provider_source.diagnostics.get("estimator_branches") and not provider_source.context.get(
            "trial_processing_evidence"
        ):
            return reference
        branch_id = source.context.get("estimator_branch_id")
        if not branch_id:
            return reference  # Original retained studies keep their parent identity.
        from cervical_imu_lab.estimation.comparison_specs import canonical_sha256

        # Root identity already covers every immutable branch array and metadata.
        return EvidenceDigest(
            f"{source.run_id}::{branch_id}",
            canonical_sha256({"root": reference.to_dict(), "branch_id": branch_id}),
        )

    def current_parent_source(self):
        provider = getattr(self, "_parent_source_provider", None)
        source = provider() if provider else None
        if source is None:
            return None
        from cervical_imu_lab.services.estimator_branches import branch_result, primary_branch_id

        selected = self.target_branch_combo.currentData() if hasattr(self, "target_branch_combo") else None
        return branch_result(source, selected or primary_branch_id(source))

    def _refresh_parent_branches(self):
        provider = getattr(self, "_parent_source_provider", None)
        source = provider() if provider else None
        if not hasattr(self, "target_branch_combo"):
            return
        from cervical_imu_lab.services.estimator_branches import iter_estimator_branches, primary_branch_id

        combo = self.target_branch_combo
        selected = combo.currentData()
        combo.blockSignals(True)
        combo.clear()
        if source is not None:
            for branch_id, result in iter_estimator_branches(source).items():
                combo.addItem(result.algorithm_name, branch_id)
            preferred = selected or primary_branch_id(source)
            combo.setCurrentIndex(max(0, combo.findData(preferred)))
        combo.blockSignals(False)
        combo.setEnabled(source is not None)

    def parent_processing_snapshot(self):
        source = self.current_parent_source()
        if source is None:
            return None
        evidence = source.context.get("trial_processing_evidence", {})
        if not isinstance(evidence, Mapping):
            evidence = {}
        required = {"sensor_ids", "axes_sensor_frame", "explained_variance", "source_sha256",
                    "calibration_window_s", "calibration_thresholds"}
        threshold_keys = {"minimum_acc_norm_g", "maximum_acc_norm_g", "maximum_corrected_gyro_rms_deg_s"}
        missing = {
            trial for trial in self._selected_trial_ids()
            if not isinstance(evidence.get(trial), Mapping)
            or not required.issubset(evidence[trial])
            or any(evidence[trial][key] is None for key in required)
            or not isinstance(evidence[trial]["calibration_thresholds"], Mapping)
            or not threshold_keys.issubset(evidence[trial]["calibration_thresholds"])
        }
        if missing:
            raise ValueError(
                "Selected RUN lacks frozen calibration/axis evidence for "
                + ", ".join(sorted(missing))
                + "; generate a new Processing RUN"
            )
        return EvidenceSnapshot(
            "methods:parent_processing",
            json.dumps(
                canonicalize({
                    "schema": "methods_parent_processing.v1",
                    **({"video_draft_predictions": True}
                       if source.context.get("video_draft_predictions") else {}),
                    "parent_run": self.current_parent_run().to_dict(),
                    "trials": {trial: evidence[trial] for trial in self._selected_trial_ids()},
                    "trial_video_alignments": {
                        trial: record
                        for trial, record in source.context.get("trial_video_alignments", {}).items()
                        if trial in self._selected_trial_ids()
                    },
                    **({"processing_geometry": source.context["processing_geometry"]}
                       if "processing_geometry" in source.context else {}),
                    **({"processing_geometry_by_trial": {
                        trial: snapshot for trial, snapshot in
                        source.context["processing_geometry_by_trial"].items()
                        if trial in self._selected_trial_ids()}}
                       if "processing_geometry_by_trial" in source.context else {}),
                    **({"processing_geometry_sources": source.context["processing_geometry_sources"],
                        "processing_geometry_policy": source.context["processing_geometry_policy"]}
                       if "processing_geometry_sources" in source.context else {}),
                })
            ),
        )

    def result_matches_parent(self, result):
        if not hasattr(self, "_parent_run_provider"):
            return True  # Standalone historical inspection remains supported.
        parent = self.current_parent_run()
        return parent is not None and result.manifest.parent_run == parent

    def historical_view_allowed(self, result):
        """An explicit inspection choice, never scientific ownership or execution authority."""
        if result is None:
            return False
        choice = getattr(self, "_historical_view", None)
        parent = self.current_parent_run()
        return bool(choice and choice.get("execution_key") == comparison_execution_key(result)
                    and choice.get("view_parent") == (parent.to_dict() if parent else None))

    def study_source_label(self, result, *, include_branch=True):
        parent = result.manifest.parent_run
        if parent is None:
            return "Unlinked study (original parent not recorded)"
        from cervical_imu_lab.services.estimator_branches import BRANCH_LABELS

        root, _, branch = parent.name.partition("::")
        names = getattr(getattr(self.window(), "chrome", None), "names", None)
        label = names.names.get(root, root) if names is not None else root
        return label + (f" · {BRANCH_LABELS.get(branch, branch)}" if branch and include_branch else "")

    def validate_parent_run(self, manifest=None):
        if not hasattr(self, "_parent_run_provider"):
            return
        parent = self.current_parent_run()
        if parent is None:
            raise ValueError("Select a committed main RUN before checking or executing Methods "
                             "using the RUN selector at the top of the window")
        if manifest is not None and manifest.parent_run != parent:
            raise ValueError("Main RUN changed after Check setup; check and execute Methods for this RUN")

    def sync_parent_run(self, *_args, force=False):
        if not hasattr(self, "_parent_run_provider"):
            return
        self._refresh_parent_branches()
        parent = self.current_parent_run()
        if not force and parent == self._parent_run:
            return
        previous_root = self._parent_run.name.split("::", 1)[0] if self._parent_run else None
        self._parent_run = parent
        source = self.current_parent_source()
        if source is not None:
            from cervical_imu_lab.estimation.comparison_specs import (
                FunctionalAxisSource,
                StaticCalibrationSource,
            )

            if source.run_id != previous_root:
                context = (
                    self._session_context_provider()
                    if getattr(self, "_session_context_provider", None)
                    else {}
                )
                cohort = context.get("analysis_cohort_trial_ids", tuple(source.trial_series))
                self._selected_trial_snapshot = tuple(
                    trial for trial in cohort if trial in source.trial_series
                )
                self._trial_source_snapshot = {
                    trial: source.source_hashes.get(trial) or source.source_hashes.get(f"trial:{trial}", "")
                    for trial in self._selected_trial_snapshot
                }
                self.scope_combo.blockSignals(True)
                self.scope_combo.setCurrentIndex(self.scope_combo.findData("data_qc_included"))
                self.scope_combo.blockSignals(False)
                self.scope_detail_combo.blockSignals(True)
                self.scope_detail_combo.clear()
                self.scope_detail_combo.addItem(
                    f"Shared cohort snapshot · N={len(self._selected_trial_snapshot)}",
                    self._selected_trial_snapshot,
                )
                self.scope_detail_combo.blockSignals(False)
            for combo, value in (
                (self.static_combo, StaticCalibrationSource.AUTOMATIC_QUIET_WINDOW),
                (self.axis_combo, FunctionalAxisSource.SAME_TRIAL),
            ):
                combo.blockSignals(True)
                combo.setCurrentIndex(combo.findData(value))
                combo.blockSignals(False)
            self._refresh_family_choices()
        replaced_result = False
        if self._result is not None:
            self._available_results.setdefault(comparison_execution_key(self._result), self._result)
        if self._result is None or not (
            self.result_matches_parent(self._result) or self.historical_view_allowed(self._result)
        ):
            self._historical_view = None
            replaced_result = True
            unresolved = (
                self._unavailable_result_id
                if force and self._unavailable_result_id not in self._available_results
                else None
            )
            self._result = (
                None
                if unresolved
                else next(
                    (
                        result
                        for result in reversed(tuple(self._available_results.values()))
                        if self.result_matches_parent(result)
                    ),
                    None,
                )
            )
            self._displayed_draft_identity = None
            self._unavailable_result_id = unresolved
            self._clear_figure_host()
            # Neither numerical tables nor downstream source shortcuts may keep
            # showing the previous parent's results under the new RUN heading.
            self.attempt_table.setRowCount(0)
            self.metrics_table.setRowCount(0)
            self._metric_tables = ()
            if self._result is not None:
                self._populate_result()
            else:
                message = (
                    "Methods not run for this RUN. Check setup and execute Methods."
                    if parent
                    else "Select a committed main RUN in the top RUN selector to use Methods."
                )
                self.result_summary.setText(message)
                self.progress_label.setText(message)
                self.progress.setValue(0)
                self.figure_host_layout.addWidget(muted_label(message))
        if replaced_result:
            self._populate_figure_comparators()
        elif force and self._result is not None:
            self._populate_result()
        self.set_result_choices(self._available_results)
        self._update_result_identity()
        self._invalidate_manifest()

    def validate_parent_sources(self):
        """Methods can use a subset, but not other revisions of its parent's trials."""
        provider = getattr(self, "_parent_source_provider", None)
        if provider is None:
            return
        source = self.current_parent_source()
        if source is None:
            raise ValueError("Select a committed main RUN first")
        context = self._session_context_provider() if getattr(self, "_session_context_provider", None) else {}
        cohort = context.get("analysis_cohort_trial_ids")
        if cohort is not None and set(self._selected_trial_ids()) - set(cohort):
            raise ValueError(
                "Methods trials must be a subset of the shared analysis cohort; refresh the trial selection"
            )
        current = self.adapter.comparison_source_digests(self._selected_trial_ids())
        geometry_snapshot = source.context.get("processing_geometry")
        if (geometry_snapshot is None and source.diagnostics.get("initial_geometry", {}).get("source_kind")
                == "video_holder_geometry"):
            raise ValueError("Selected video-geometry RUN lacks a frozen mapping/time snapshot; "
                             "generate a new Processing RUN")
        if geometry_snapshot is not None and hasattr(self.adapter, "get_geometry_provider"):
            from cervical_imu_lab.services.processing_geometry import restore_geometry

            restore_geometry(geometry_snapshot)
            # The executor restores this immutable geometry, not the editable
            # session draft (including its later Segment start edits).
        for name, digest in current.items():
            if (
                name.startswith("geometry:")
                and geometry_snapshot is None
                and source.source_hashes.get(name.removeprefix("geometry:")) != digest
            ):
                raise ValueError(
                    "Current geometry differs from the selected RUN; "
                    "restore its geometry before executing Methods"
                )
        for trial_id in self._selected_trial_ids():
            if trial_id not in source.trial_series:
                raise ValueError(f"{trial_id} is not included in the selected main RUN")
            digest = source.source_hashes.get(trial_id) or source.source_hashes.get(f"trial:{trial_id}")
            if digest != self._trial_source_snapshot.get(trial_id):
                raise ValueError(f"{trial_id} source does not match the selected main RUN")


def primary_run_reference(window):
    result = primary_run_result(window)
    if result is None:
        return None
    # Analysis already computes and checks this content identity at registration.
    return EvidenceDigest(result.run_id, window.analysis_workspace._digests[result.run_id])


def primary_run_result(window):
    result = window.analysis_workspace.result
    deferred = getattr(window, "_deferred_workspace", None)
    if result is None and deferred is not None and not deferred.ready("analysis"):
        # Methods may load its exact parent before the hidden Analysis owner.
        # The worker has already resolved and verified this resident object;
        # never materialize a descriptor or choose another source on the UI thread.
        selected = window.analysis_workspace.capture_state().get("selected_run_id")
        result = getattr(window, "_session_all_runs", {}).get(selected)
    if result is None or result.mode.value != "committed":
        return None
    retained = {item.run_id for item in window.ledger.values()}
    retained.update(getattr(window, "_session_history_bindings", {}).get("ledger_ids", ()))
    if result.run_id not in retained:
        return None
    return result
