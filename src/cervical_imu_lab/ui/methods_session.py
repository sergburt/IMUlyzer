"""Narrow Sessions/Methods bridge; no numerical or visualization ownership."""

from __future__ import annotations

import re
import weakref
from collections.abc import Mapping

from cervical_imu_lab.estimation.comparison_specs import (
    ComparisonFamily,
    FunctionalAxisSource,
    ReconstructionMode,
    ScopeKind,
    StaticCalibrationSource,
)
from cervical_imu_lab.estimation.corpus_comparison import ComparisonEvidenceResolver
from cervical_imu_lab.loading_diagnostics import loading_stage
from cervical_imu_lab.services.calibration_review import (
    CalibrationReviewStore,
    acceptance_matches_result,
    configuration_sha256,
)
from cervical_imu_lab.services.methods_evidence import (
    AXIS_SELECTION_NAME,
    MethodsCalibrationSnapshot,
    axes_from_snapshot,
    build_session_calibration_snapshot,
)
from cervical_imu_lab.services.methods_figures import METHODS_FIGURES
from cervical_imu_lab.services.methods_study import StudyDraft, build_effective_study

_SHA = re.compile(r"^[0-9a-f]{64}$")


class MethodsSessionBridge:
    """Resolve typed registry records on explicit actions, never scrape review controls."""

    def __init__(self, window) -> None:
        self._window = weakref.ref(window)

    @property
    def window(self):
        window = self._window()
        if window is None:
            raise ValueError("Methods session is closed")
        return window

    def context(self) -> dict:
        window = self.window
        record = getattr(getattr(window, "sessions", None), "record", None)
        trials = tuple(item.trial_id for item in window.adapter.trial_records())
        sources = {}
        if hasattr(window.adapter, "comparison_source_digests"):
            values = window.adapter.comparison_source_digests(trials)
            sources = {trial_id: values.get(f"trial:{trial_id}", "") for trial_id in trials}
        return {
            "session_id": record["session_id"] if record else "unsaved-experiment",
            "active_trial_id": window.algorithm_tab.active_trial_id(),
            "included_trial_ids": tuple(window._selected_trials),
            "analysis_cohort_trial_ids": tuple(window.analysis_workspace._cohort_ids),
            "source_hashes": sources,
        }

    def reviews(self, trial_ids) -> MethodsCalibrationSnapshot:
        window = self.window
        if not hasattr(window.adapter, "inspect_calibration_input"):
            raise ValueError("Raw source inspection is unavailable; session calibration cannot be verified")
        context = self.context()
        return build_session_calibration_snapshot(
            session_id=context["session_id"],
            trial_ids=trial_ids,
            source_hashes=context["source_hashes"],
            review_store=CalibrationReviewStore.from_dict(window.calibration_tab.capture_reviews()),
            input_provider=window.adapter.inspect_calibration_input,
            configuration_sha256=configuration_sha256(window.algorithm_tab.parameter_values()),
            accepted_results=window.calibration_tab._evidence_results,
        )

    def validate_reviews(self, snapshot: MethodsCalibrationSnapshot) -> tuple[str, ...]:
        """Cheap current registry check; actual file bytes are checked by the draft gate."""
        window = self.window
        context = self.context()
        store = CalibrationReviewStore.from_dict(window.calibration_tab.capture_reviews())
        configuration = configuration_sha256(window.algorithm_tab.parameter_values())
        errors = []
        if context["session_id"] != snapshot.session_id:
            errors.append("the calibration snapshot belongs to another session scope")
        for receipt in snapshot.receipts:
            review = receipt.review
            current = store.get(review.scope)
            if current is None or current.to_dict() != review.to_dict():
                errors.append(
                    f"{receipt.trial_id}: Data QC review changed or is unavailable; refresh explicitly"
                )
            if context["source_hashes"].get(receipt.trial_id) != review.scope.source_sha256:
                errors.append(f"{receipt.trial_id}: selected source revision changed or is unavailable")
            if review.config_sha256 != configuration:
                errors.append(
                    f"{receipt.trial_id}: current Data QC configuration differs from the reviewed request"
                )
            if review.acceptance is not None:
                result = window.calibration_tab._evidence_results.get(review.acceptance.result_id)
                if result is None or not acceptance_matches_result(review, result):
                    errors.append(f"{receipt.trial_id}: referenced core acceptance is unavailable or changed")
        return tuple(errors)

    def changed(self, *_args) -> None:
        window = self.window
        if not window._session_restoring:
            window.imu_comparison_tab.external_evidence_changed()

    def review_in_data_qc(self, trial_id: str) -> None:
        window = self.window
        model = window.project_tab.trial_model
        row = next((row for row in range(model.rowCount()) if model.trial_at(row).trial_id == trial_id), None)
        if row is None:
            window.statusBar().showMessage(f"Data QC trial is unavailable: {trial_id}")
            return
        restoring = window._session_restoring
        window._session_restoring = True
        try:
            window.project_tab.table.selectRow(row)
            window.algorithm_tab.set_active_trial(trial_id)
            window.navigate_view("calibration")
        finally:
            window._session_restoring = restoring
        window._sync_calibration_scope()


def bind_methods_session(window) -> None:
    bridge = MethodsSessionBridge(window)
    window._methods_session_bridge = bridge
    window.imu_comparison_tab.bind_session_evidence(
        context_provider=bridge.context,
        review_provider=bridge.reviews,
        review_validator=bridge.validate_reviews,
    )
    window.imu_comparison_tab.reviewInDataQcRequested.connect(bridge.review_in_data_qc)
    window.calibration_tab.reviewChanged.connect(bridge.changed)
    window.algorithm_tab.parameterValuesChanged.connect(bridge.changed)
    from .methods_run_binding import primary_run_reference, primary_run_result

    tab = window.imu_comparison_tab
    tab._parent_source_provider = lambda: primary_run_result(window)
    tab.bind_parent_run(lambda: primary_run_reference(window))
    window.analysis_workspace.stateChanged.connect(
        lambda: tab.sync_parent_run() if not window._session_restoring else None
    )


def validate_methods_state(payload: Mapping) -> None:
    """Reject malformed new state before replacing the live session workspace.

    Incomplete drafts and unavailable references may be retained, but are never
    executable without a fresh check. No current sources fill absent saved fields.
    """
    if not isinstance(payload, Mapping) or payload.get("schema") != "methods_workspace.v1":
        raise ValueError("Unsupported Methods workspace state")
    required = {
        "schema",
        "family",
        "preset",
        "trial_ids",
        "trial_sources",
        "variant_selections",
        "static_source",
        "axis_source",
        "reconstruction",
        "axis_digest",
        "axis_mapping",
        "session_evidence",
        "displayed_result_id",
        "displayed_draft_identity",
        "view",
        "figure_id",
        "c2_unit",
        "displayed_branches",
        "setup_width",
        "setup_collapsed",
    }
    if (
        set(payload)
        - {
            "legacy_intent",
            "sensitivity_slice",
            "sensitivity_summary",
            "selected_families",
            "parameter_grid",
            "target_estimator_branch",
            "comparison_reference",
            "historical_view",
        }
        != required
    ):
        raise ValueError("Methods workspace state has missing or unsupported fields")
    if payload.get("comparison_reference", "processing_run") not in {"processing_run", "video_measurement"}:
        raise ValueError("Unsupported Methods comparison reference")
    if payload.get("target_estimator_branch") not in {
        None,
        "causal_vqf",
        "offline_vqf",
        "complementary",
        "gyro_only",
    }:
        raise ValueError("Unsupported Methods target estimator branch")
    if "parameter_grid" in payload:
        grid = payload["parameter_grid"]
        if (
            not isinstance(grid, dict)
            or set(grid) != {"grid_tau_acc_s", "grid_spatial_lambda", "grid_huber_deg"}
            or any(not isinstance(value, str) for value in grid.values())
        ):
            raise ValueError("Methods parameter grid must retain the three editable value lists")
    if payload.get("sensitivity_slice") is not None:
        from cervical_imu_lab.services.sensitivity_views import SensitivitySlice

        SensitivitySlice(**payload["sensitivity_slice"])
    if "sensitivity_summary" in payload:
        from cervical_imu_lab.services.sensitivity_views import SensitivitySummary

        SensitivitySummary(payload["sensitivity_summary"])
    if "legacy_intent" in payload and not isinstance(payload["legacy_intent"], dict):
        raise ValueError("Legacy Methods intent must retain its original settings object")
    ComparisonFamily(payload["family"])
    families = payload.get("selected_families", [payload["family"]])
    if (
        not isinstance(families, list)
        or any(not isinstance(value, str) for value in families)
        or len(families) != len(set(families))
    ):
        raise ValueError("Methods batch must contain unique comparison families")
    for family in families:
        ComparisonFamily(family)
    StaticCalibrationSource(payload["static_source"])
    FunctionalAxisSource(payload["axis_source"])
    ReconstructionMode(payload["reconstruction"])
    if payload["preset"] not in {*[item.value for item in ScopeKind], "data_qc_included"}:
        raise ValueError("Unsupported Methods trial preset")
    trials = payload["trial_ids"]
    if not isinstance(trials, list) or any(not isinstance(item, str) or not item for item in trials):
        raise ValueError("Methods trial selection must contain explicit identifiers")
    if len(trials) != len(set(trials)):
        raise ValueError("Methods trial selection cannot repeat identities")
    for key in ("trial_sources", "axis_mapping"):
        values = payload[key]
        if not isinstance(values, dict) or any(not isinstance(item, str) or not item for item in values):
            raise ValueError(f"Methods {key} requires trial-keyed identities")
        for digest in values.values():
            if key == "trial_sources" and digest == "":
                continue  # An explicitly unavailable draft source cannot pass Check setup.
            if not isinstance(digest, str) or not _SHA.fullmatch(digest):
                raise ValueError(f"Methods {key} has an invalid source/evidence digest")
    selections = payload["variant_selections"]
    if not isinstance(selections, dict):
        raise ValueError("Methods variant selections require family-keyed stable IDs")
    for name, identifiers in selections.items():
        if not isinstance(identifiers, (tuple, list)):
            raise ValueError("Methods variant selection must be a sequence")
        build_effective_study(StudyDraft(ComparisonFamily(name), selected_variant_ids=tuple(identifiers)))
    if payload["view"] not in {"plots", "metrics", "run_details"}:
        raise ValueError("Unsupported Methods results view")
    if payload["figure_id"] not in METHODS_FIGURES or payload["c2_unit"] not in {"deg", "%"}:
        raise ValueError("Unsupported Methods figure or display unit")
    for key in ("axis_digest", "displayed_draft_identity"):
        if payload[key] is not None and (
            not isinstance(payload[key], str) or not _SHA.fullmatch(payload[key])
        ):
            raise ValueError(f"Methods {key} is not an exact digest")
    if payload["displayed_result_id"] is not None and not isinstance(payload["displayed_result_id"], str):
        raise ValueError("Methods displayed result must be an explicit identity")
    historical = payload.get("historical_view")
    if historical is not None:
        if (not isinstance(historical, Mapping)
                or set(historical) != {"execution_key", "view_parent"}
                or not isinstance(historical["execution_key"], str)
                or historical["execution_key"] != payload["displayed_result_id"]):
            raise ValueError("Historical Methods view must identify the displayed exact execution")
        parent = historical["view_parent"]
        if parent is not None and (
            not isinstance(parent, Mapping) or set(parent) != {"name", "sha256"}
            or not isinstance(parent["name"], str) or not parent["name"]
            or not isinstance(parent["sha256"], str) or not _SHA.fullmatch(parent["sha256"])
        ):
            raise ValueError("Historical Methods view requires an exact viewing parent")
    branches = payload["displayed_branches"]
    if (
        not isinstance(branches, list)
        or len(branches) != len(set(branches))
        or any(not isinstance(item, str) or not _SHA.fullmatch(item) for item in branches)
    ):
        raise ValueError("Methods display branches require unique exact configuration hashes")
    if type(payload["setup_width"]) is not int or not 1 <= payload["setup_width"] <= 20000:
        raise ValueError("Methods setup width is invalid")
    if type(payload["setup_collapsed"]) is not bool:
        raise ValueError("Methods setup collapse state must be boolean")
    if payload["session_evidence"] is not None:
        MethodsCalibrationSnapshot.from_dict(payload["session_evidence"])


def refresh_methods_catalogue(window) -> None:
    """Expose retained host-owned studies and their protected artifacts without selecting."""
    tab = window.imu_comparison_tab
    results = dict(getattr(window, "_session_comparison_results", {}))
    tab.set_result_choices(results)
    saved_axes = dict(tab._resolver.shared_axes)
    for result in results.values():
        for snapshot in result.manifest.evidence_snapshots:
            if snapshot.name == AXIS_SELECTION_NAME:
                for digest, artifact in axes_from_snapshot(snapshot).items():
                    current = saved_axes.get(digest)
                    if current is not None and (
                        current.sensor_ids != artifact.sensor_ids
                        or current.contributing_trial_ids != artifact.contributing_trial_ids
                        or current.axes_sensor_frame.tolist() != artifact.axes_sensor_frame.tolist()
                    ):
                        raise ValueError("Saved axis identity maps to conflicting immutable contents")
                    saved_axes[digest] = artifact
    tab.register_saved_axes(saved_axes)


@loading_stage("Restore Methods selections and results")
def restore_methods_view(window, state: Mapping) -> None:
    """Hydrate exact retained evidence before restoring draft/view; no live recheck."""
    validate_methods_state(state)
    tab = window.imu_comparison_tab
    evidence = state.get("session_evidence")
    if evidence is not None:
        tab._session_evidence_snapshot = MethodsCalibrationSnapshot.from_dict(evidence)
        tab._resolver = tab._session_evidence_snapshot.to_resolver(tab._resolver)
    else:
        tab._session_evidence_snapshot = None
        tab._resolver = ComparisonEvidenceResolver(
            reviewed_static=tab._resolver.reviewed_static,
            shared_axes=tab._resolver.shared_axes,
            evidence_snapshots=tuple(
                item
                for item in tab._resolver.evidence_snapshots
                if item.name != "methods:session_calibration"
            ),
        )
    refresh_methods_catalogue(window)
    selected = state.get("displayed_result_id")
    tab._result = getattr(window, "_session_comparison_results", {}).get(selected)
    tab.restore_methods_state(dict(state))
    tab.sync_parent_run(force=True)
    if selected is not None and tab._result is None:
        tab.executed_identity.setText(f"Unavailable executed study: {selected}; no substitute selected")


def migrate_legacy_methods_view(window, payload: Mapping) -> list[str]:
    """Retain legacy editable intent independently of historical executed evidence.

    Old list rows used the fixed family order now represented by stable variant
    IDs. Missing scope/revision cannot be filled from today's active trial/corpus.
    Original controls remain an inspectable, resavable provenance attachment.
    """
    import copy

    from cervical_imu_lab.persistence.comparison_bundle import _parse_manifest

    tab = window.imu_comparison_tab
    controls = payload.get("settings", {}).get("imu_comparison", {})
    domain = payload.get("domain", {})
    refresh_methods_catalogue(window)
    state = tab.capture_methods_state()
    state["legacy_intent"] = copy.deepcopy(controls)
    warnings = ["Legacy Methods draft retained; Check setup is required before execution."]
    for key, old in (
        ("family", "family_combo"),
        ("preset", "scope_combo"),
        ("static_source", "static_combo"),
        ("axis_source", "axis_combo"),
        ("reconstruction", "reconstruction_combo"),
        ("figure_id", "figure_combo"),
        ("c2_unit", "c2_unit_combo"),
    ):
        if old in controls and controls[old].get("data") is not None:
            state[key] = controls[old]["data"]
    detail = controls.get("scope_detail_combo", {}).get("data")
    if isinstance(detail, str) and detail:
        trials = [detail]
    elif isinstance(detail, (list, tuple)) and all(isinstance(item, str) and item for item in detail):
        trials = list(dict.fromkeys(detail))
    else:
        trials = []
        warnings.append("Legacy trial membership is ambiguous; explicitly refresh/select trials.")
    state["trial_ids"] = trials
    saved = domain.get("comparison_manifest")
    manifest = _parse_manifest(saved) if saved is not None else None
    sources = {item.name: item.sha256 for item in manifest.sources} if manifest else {}
    state["trial_sources"] = {trial: sources.get(f"trial:{trial}", "") for trial in trials}
    if any(not digest for digest in state["trial_sources"].values()):
        warnings.append(
            "Legacy draft has no exact saved source revision for some trials; refresh explicitly."
        )
    # No artifact is chosen just because it was first in an old imported registry.
    state["axis_digest"] = None
    state["axis_mapping"] = {}
    state["session_evidence"] = None
    study = build_effective_study(StudyDraft(state["family"]))
    checked = controls.get("comparator_list", {}).get("checked")
    state["variant_selections"] = {}
    if isinstance(checked, list):
        rows = {int(row): value for row, value in checked}
        if set(rows) == set(range(len(study.variants))):
            selected = [variant.variant_id for row, variant in enumerate(study.variants) if rows[row] == 2]
            state["variant_selections"][state["family"]] = selected
        else:
            state["variant_selections"][state["family"]] = []
            warnings.append("Legacy variant rows cannot be mapped exactly; explicitly select variants.")
    else:
        state["variant_selections"][state["family"]] = []
        warnings.append("Legacy variant selection is unavailable; explicitly select variants.")
    if state["family"] == ComparisonFamily.FIXED_PARAMETER_GRID:
        # The accepted grid never supports an arbitrary subset.
        selected = state["variant_selections"].pop(state["family"], [])
        if len(selected) != 27:
            state["trial_sources"] = {trial: "" for trial in trials}
            warnings.append("Grid requires all 27 cells; confirm scope explicitly before checking.")
    state["displayed_draft_identity"] = None
    state["displayed_branches"] = [
        item["data"]
        for item in controls.get("figure_comparator_combo", {}).get("checked", [])
        if item.get("checked") and isinstance(item.get("data"), str)
    ]
    restore_methods_view(window, state)
    tab.preflight_label.setText(" · ".join(warnings))
    return warnings
