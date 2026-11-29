"""Explicit experiment-domain bindings for a fresh workbench tab set.

No worker launch, completion signal, or evidence qualification occurs on restore.
Mutable controls and immutable scientific results are deliberately separate.
"""

from __future__ import annotations

import copy
import json
import shutil
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path

from PySide6.QtCore import QByteArray

from cervical_imu_lab.domain.models import SensorCoordinate, SensorGeometry
from cervical_imu_lab.loading_diagnostics import loading_call, loading_event, loading_stage
from cervical_imu_lab.persistence.comparison_bundle import (
    _parse_manifest,
    load_comparison_bundle,
)
from cervical_imu_lab.persistence.comparison_compact import export_compact_bundle as export_comparison_bundle
from cervical_imu_lab.persistence.hashing import hash_file
from cervical_imu_lab.persistence.session_history import (
    RunHistoryCatalogue,
    load_session_graph,
    save_session_history,
)
from cervical_imu_lab.services import RunLedger, RunMode, RunResult

from .retired_workspace import RetiredWorkspace, active_controls, validate_retired_envelope
from .session_save_io import save_io
from .session_video import capture_video, load_shared_video_state, load_video_results, restore_video
from .session_widget_state import capture_controls, control_inventory, restore_controls

SCHEMA = "cervical_imu_lab.workspace_session.v2"
SUPPORTED_SCHEMAS = {SCHEMA, "cervical_imu_lab.workspace_session.v1"}


@dataclass
class PreparedWorkspace:
    """Single-load ownership of checked bytes decoded before replacing live UI.

    Not a persistent/object-ID cache. The controller verifies the exact snapshot
    inventory again in its worker before handing these objects to the UI.
    """

    root: Path | None = None
    files: dict[str, str] = field(default_factory=dict)
    graph: dict | None = None
    domain: dict | None = None
    video_graph: dict | None = None
    video_shared: object = None
    video_registry: object = None
    comparisons: dict = field(default_factory=dict)
    comparison_manifest: object = None
    recovery_snapshot_root: Path | None = None
    ready: bool = False
    verified: bool = False
    snapshot_lease: object = None
    metadata_only: bool = False
    methods_history_control_keys: tuple[str, ...] = ()

    def _file_inventory(self):
        if self.snapshot_lease is not None and self.snapshot_lease.root == self.root:
            self.snapshot_lease.assert_intact()
            return dict(self.snapshot_lease.files)
        return {str(path.relative_to(self.root)): hash_file(path)
                for path in sorted(self.root.rglob("*")) if path.is_file()}

    def begin(self, root):
        self.root = Path(root).resolve()
        self.ready = self.verified = False
        self.graph = self.domain = self.video_graph = self.video_shared = self.video_registry = None
        self.comparisons.clear()
        self.comparison_manifest = None
        self.files = self._file_inventory()

    @loading_stage("Verify prepared session files before UI handoff")
    def verify_files(self):
        self.verified = False
        if not self.ready or self.root is None:
            raise ValueError("Session preparation is incomplete")
        if self.files != self._file_inventory():
            raise ValueError("Session artifacts changed during loading; retry without replacing live state")
        self.verified = True

    def require_verified(self, root):
        if not self.ready or not self.verified or self.root != Path(root).resolve():
            raise ValueError("Prepared session has not been verified for this snapshot")


TAB_ATTRIBUTES = {
    "project": "project_tab",
    "calibration": "calibration_tab",
    "algorithm": "algorithm_tab",
    "overlay": "overlay_tab",
    "differences": "differences_tab",
    "runs": "runs_tab",
    "imu_comparison": "imu_comparison_tab",
    "video_tracking": "video_tracking_tab",
}


def _owned(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or path == root.resolve():
        raise ValueError("Session artifact path escapes its snapshot")
    return path


def _read_result_graph(path, domain, video=None):
    """Prepare the active closure; leave other RUNs as explicit descriptors."""
    from .session_load_io import load_checkpoint

    # The callback consults the current load context, including a later user-
    # initiated history selection; do not retain a completed operation's event.
    graph = load_session_graph(path, checkpoint=load_checkpoint)
    catalogue = graph["runs"]
    if not isinstance(catalogue, RunHistoryCatalogue):
        return graph
    active = {graph.get("current_id")}
    views = domain.get("consolidated_views", {})
    active.add(views.get("analysis", {}).get("selected_run_id"))
    active.add(((video or {}).get("imu_selection") or {}).get("run_id"))
    # Review sources are small identity records; their numerical proofs must be
    # resolved before a saved acceptance can qualify a loaded workspace.
    def review_ids(value):
        if isinstance(value, Mapping):
            acceptance = value.get("acceptance")
            if isinstance(acceptance, Mapping):
                active.add(acceptance.get("result_id"))
            for child in value.values():
                review_ids(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                review_ids(child)
    review_ids(domain.get("calibration_reviews", {}))
    graph["runs"] = dict(catalogue.descriptors)
    graph["runs"].update(catalogue.resolve_many(
        key for key in active if key is not None and key in catalogue))
    graph["_history_catalogue"] = catalogue
    return graph


def _reference(path) -> dict | None:
    if not path:
        return None
    path = Path(path)
    return {"path": str(path), "sha256": (
        save_io("Hashing source reference", hash_file, path) if path.is_file() else None)}


def _check_reference(reference, warnings, label) -> Path | None:
    if not reference:
        return None
    path = Path(reference["path"])
    if not path.exists():
        warnings.append(f"{label} is missing: {path}")
        return None
    if reference.get("sha256") and (not path.is_file() or hash_file(path) != reference["sha256"]):
        warnings.append(f"{label} changed since this session was saved: {path}")
        return None
    return path


@dataclass(frozen=True)
class _SavedGeometryProvider:
    """Exact numerical provider snapshot, without reinterpreting its source frame."""

    geometry: SensorGeometry
    source_kind: str
    cache_identity: str
    metadata: Mapping
    hashes: Mapping

    def get_geometry(self, *, base_sensor_id="S8"):
        if base_sensor_id != self.geometry.base_sensor_id:
            raise ValueError("Saved geometry base sensor differs from request")
        return self.geometry

    def describe(self):
        return dict(self.metadata)

    def source_hashes(self):
        return dict(self.hashes)


def _capture_geometry(adapter):
    if not hasattr(adapter, "get_geometry_provider"):
        return None
    provider = adapter.get_geometry_provider()
    geometry = provider.get_geometry(base_sensor_id="S8")
    return {
        "geometry": asdict(geometry),
        "source_kind": provider.source_kind,
        "cache_identity": provider.cache_identity,
        "metadata": provider.describe(),
        "hashes": provider.source_hashes(),
        "source": _reference(geometry.source_path if "://" not in str(geometry.source_path) else None),
    }


def _restore_geometry(adapter, value, warnings):
    if value is None:
        if hasattr(adapter, "reset_geometry_provider"):
            adapter.reset_geometry_provider()
        return
    if not hasattr(adapter, "set_geometry_provider"):
        raise ValueError("Adapter cannot restore the session's exact geometry provider")
    fields = dict(value["geometry"])
    fields["coordinates"] = tuple(SensorCoordinate(**row) for row in fields["coordinates"])
    provider = _SavedGeometryProvider(
        SensorGeometry(**fields),
        value["source_kind"],
        value["cache_identity"],
        value["metadata"],
        value["hashes"],
    )
    adapter.set_geometry_provider(provider)
    _check_reference(value.get("source"), warnings, "Geometry source (saved coordinates retained)")


def _capture_evidence(tab, root):
    rows = []
    origins = getattr(tab, "_session_evidence_origins", {})
    for role, paths in (
        ("reviewed_static", (tab._reviewed_static_path,)),
        ("shared_axes", tab._shared_axes_paths),
    ):
        for index, source in enumerate(paths):
            if source is None:
                continue
            source = Path(source)
            original = origins.get(str(source), str(source))
            row = {
                "role": role,
                "original_path": original,
                "artifact": None,
                "sha256": save_io("Verifying evidence", hash_file, source) if source.is_file() else None,
            }
            if source.is_file():
                relative = f"workspace/evidence/{role}_{index}.json"
                target = _owned(root, relative)
                target.parent.mkdir(parents=True, exist_ok=True)
                save_io("Copying evidence", shutil.copy2, source, target)
                row["artifact"] = relative
            rows.append(row)
    return rows


def capture_workspace(window, snapshot_dir: Path) -> dict:
    """Capture controls plus every retained result; serializer failure aborts save."""
    root = Path(snapshot_dir)
    deferred = getattr(window, "_deferred_workspace", None)
    retired = getattr(window, "_retired_workspace", None)
    def ready(group):
        return deferred is None or deferred.ready(group)
    if deferred is not None:
        save_io("Preserving deferred saved artifacts", deferred.preserve_artifacts, root)
    elif retired is not None:
        save_io("Preserving historical artifacts", retired.preserve_artifacts, root)
    (root / "workspace").mkdir(parents=True, exist_ok=True)
    settings = {key: capture_controls(getattr(window, attr)) for key, attr in TAB_ATTRIBUTES.items()}
    settings["_processing_video_segments"] = window.algorithm_tab.video.capture_segments()
    # These tables are generated projections, not investigator-editable settings.
    settings["imu_comparison"].pop("attempt_table", None)
    settings["_domain"] = {
        "selected_trials": list(window._selected_trials),
        "calibration_request_mode": window.calibration_tab._request_mode,
        "run_display_names": dict(window.chrome.names.names),
    }
    # Settings-only duplication retains draft intent, never accepted evidence or
    # an executed-result reference. Full Sessions retain those in typed domain state.
    methods_template = copy.deepcopy(window.imu_comparison_tab.capture_methods_state())
    methods_template.update(
        session_evidence=None, displayed_result_id=None, displayed_draft_identity=None,
        displayed_branches=[],
    )
    settings["_domain"]["methods_study"] = methods_template
    settings["_consolidated_controls"] = {
        "data_qc": capture_controls(window.data_qc_workspace),
        "methods": capture_controls(window.methods_workspace),
    }
    comparison = window.imu_comparison_tab
    context = window.algorithm_tab.video
    runs = {key: value for key, value in (retired.graph_state.get("runs", {}) if retired else {}).items()
            if isinstance(value, RunResult)}
    from cervical_imu_lab.services.run_result_bundle import run_result_semantic_sha256

    for result in (
        *getattr(window, "_session_all_runs", {}).values(),
        *window.ledger.values(),
        *window.analysis_workspace._runs.values(),
        *window.calibration_tab._evidence_results.values(),
        window.current_result,
    ):
        if isinstance(result, RunResult):
            previous = runs.get(result.run_id)
            if (
                previous is not None
                and previous is not result
                and save_io("Checking RUN identities", lambda old=previous, new=result:
                            run_result_semantic_sha256(old) != run_result_semantic_sha256(new))
            ):
                raise ValueError("One saved run identity refers to different immutable numerical results")
            runs[result.run_id] = result
    graph = {
        "kept_preview_ids": sorted(getattr(window, "_session_kept_preview_ids", set())),
        "runs": runs,
        "ledger_ids": list(dict.fromkeys([
            *getattr(window, "_session_history_bindings", {}).get("ledger_ids", ()),
            *(item.run_id for item in window.ledger.values()),
            # Recover the precise completed current result if a previous UI
            # installation stopped before registering it. Never promote previews
            # or unrelated historical artifacts merely because they are retained.
            *([window.current_result.run_id] if isinstance(window.current_result, RunResult)
              and window.current_result.mode is RunMode.COMMITTED else []),
        ])),
        "current_id": window.current_result.run_id if window.current_result is not None else None,
        "context_proxy_time": context._proxy_time,
        "context_proxy_angle": context._proxy_angle,
        "geometry": _capture_geometry(window.adapter),
        "processing_video_geometry": window.algorithm_tab.geometry_controls.capture_available(),
        "processing_tracking_selections": window.algorithm_tab.geometry_controls.capture_tracking_selection(),
        "processing_allow_workbook_fallback": (
            window.algorithm_tab.geometry_controls.allow_fallback.isChecked()),
    }
    if retired is not None:
        graph = retired.graph(graph)
    graph_file = "workspace/history.json"
    if deferred is not None:
        graph = deferred.graph(graph)
    save_io("Saving indexed RUN history", save_session_history, graph, root / graph_file,
            previous=getattr(window, "_session_run_catalogue", None))
    from cervical_imu_lab.services.comparison_registry import (
        comparison_execution_key,
        normalize_execution_registry,
        register_execution,
    )

    comparisons = normalize_execution_registry(getattr(window, "_session_comparison_results", {}))
    if comparison._result is not None:
        register_execution(comparisons, comparison._result)
    comparison_files = []
    for index, (identity, result) in enumerate(comparisons.items() if ready("methods") else ()):
        relative = f"workspace/comparison_{index:04d}.imucmp"
        save_io("Saving Methods comparisons", export_comparison_bundle, result, root / relative)
        comparison_files.append({"id": identity, "artifact": relative})
    if not ready("methods"):
        comparison_files = copy.deepcopy(deferred.payload.get("comparisons", []))
    domain = {
        "timing_sensitivity": window.methods_workspace.timing_sensitivity.capture_artifact(),
        "consolidation_schema": 1,
        "calibration_reviews": window.calibration_tab.capture_reviews(),
        "consolidated_views": window.sessions._consolidated_state(),
        "selected_trials": list(window._selected_trials),
        "project_active_row": window.project_tab.table.currentIndex().row(),
        "runs_selected_id": window.runs_tab.selected_result(resolve=False).run_id
        if window.runs_tab.selected_result(resolve=False) is not None
        else None,
        "calibration_request_mode": window.calibration_tab._request_mode,
        "run_display_names": dict(window.chrome.names.names),
        "comparison_active_trial": comparison._active_trial_id,
        "comparison_identity_schema": "execution_receipt_v1",
        "comparison_manifest": capture_comparison_manifest(comparison._manifest, comparisons, root)
        if ready("methods") else None,
        "comparison_current_id": comparison_execution_key(comparison._result)
        if comparison._result is not None
        else None,
        "comparison_evidence": _capture_evidence(comparison, root) if ready("methods") else [],
        "comparison_panel_hidden": {
            name: getattr(comparison, name).isHidden()
            for name in ("setup_panel", "attempts_card")
        },
        "context_video": _reference(context._video_path),
        "trial_sources": {
            trial.trial_id: _reference(trial.source_path)
            for trial in window.adapter.trial_records()
            if trial.source_path
        } if ready("processing") else {},
        "playback": {
            "time": window.clock.time,
            "minimum": window.clock.minimum,
            "maximum": window.clock.maximum,
            "speed": window.clock.speed,
            "loop": window.clock.loop,
        },
        "interface": {
            "scale": window.interface_scale.percent,
            "top_bar_hidden": window.hide_top_bar_action.isChecked(),
            "geometry": bytes(window.saveGeometry()).hex(),
        },
    }
    if hasattr(window.analysis_workspace, "capture_artifacts") and (
            ready("analysis") or window.analysis_workspace.has_saved_artifacts):
        domain["analysis_figure_artifacts"] = window.analysis_workspace.capture_artifacts(root)
    domain["supplementary_artifacts"] = save_io(
        "Saving Supplementary artwork", window.analysis_workspace.supplementary.artifacts.capture, root)
    if deferred is not None:
        settings = deferred.settings(settings)
        domain = deferred.domain(domain)
    if retired is not None:
        settings = retired.settings(settings)
        domain = retired.domain(domain)
        domain["consolidated_views"] = retired.views(domain["consolidated_views"])
    video = (capture_video(window.video_tracking_tab, root) if ready("video")
             else copy.deepcopy(deferred.payload.get("video", {})))
    if not ready("video") and getattr(window, "_deferred_shared_video_installed", False):
        from .session_video import capture_shared_video

        video.pop("shared_measurements", None)
        video["shared_measurements_bundle"] = capture_shared_video(window.shared_video_registry, root)
    return {
        "schema": SCHEMA,
        "settings": settings,
        "domain": domain,
        "result_graph": graph_file,
        "comparisons": comparison_files,
        "video": video,
    }


def capture_comparison_manifest(manifest, comparisons, root):
    """Keep huge immutable evidence out of the UI-thread session JSON."""
    if manifest is None:
        return None
    for identity, result in comparisons.items():
        if result.manifest is manifest or result.manifest.manifest_sha256 == manifest.manifest_sha256:
            return {"result": identity}
    relative = "workspace/comparison_draft.json"

    def write():
        target = _owned(root, relative)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(manifest.to_dict(), ensure_ascii=False), encoding="utf-8")

    save_io("Saving Methods draft evidence", write)
    return {"artifact": relative}


def restore_comparison_manifest(descriptor, comparisons, root):
    if descriptor is None:
        return None
    if "result" in descriptor:
        if descriptor["result"] not in comparisons:
            raise ValueError("Exact Methods draft result is missing")
        return comparisons[descriptor["result"]].manifest
    if "artifact" in descriptor:
        descriptor = json.loads(_owned(root, descriptor["artifact"]).read_text(encoding="utf-8"))
    return _parse_manifest(descriptor)


def _restore_comparison(window, payload, graph, root, warnings, *, prepared=None):
    from cervical_imu_lab.estimation.corpus_comparison import ComparisonEvidenceResolver

    tab = window.imu_comparison_tab
    domain = payload["domain"]
    loaded = {}
    for item in payload.get("comparisons", []):
        loaded[item["id"]] = (prepared.comparisons[item["id"]] if prepared is not None
                              else load_comparison_bundle(_owned(root, item["artifact"])))
    if prepared is not None:
        loaded.update(prepared.comparisons)
    from cervical_imu_lab.services.comparison_registry import normalize_execution_registry

    window._session_comparison_results = normalize_execution_registry(loaded)
    tab._result = loaded.get(domain.get("comparison_current_id"))
    tab._active_trial_id = domain.get("comparison_active_trial", tab._active_trial_id)
    reviewed = None
    axes = []
    tab._session_evidence_origins = {}
    for row in domain.get("comparison_evidence", []):
        if not row.get("artifact"):
            warnings.append(f"Comparison evidence is missing: {row['original_path']}")
            continue
        source = _owned(root, row["artifact"])
        if hash_file(source) != row["sha256"]:
            raise ValueError("Saved comparison evidence hash mismatch")
        tab._session_evidence_origins[str(source)] = row["original_path"]
        if row["role"] == "reviewed_static":
            reviewed = source
        else:
            axes.append(source)
    tab._reviewed_static_path = reviewed
    tab._shared_axes_paths = tuple(axes)
    tab._resolver = ComparisonEvidenceResolver.from_json_files(
        reviewed_static_path=reviewed, shared_axes_paths=tuple(axes)
    )
    tab.evidence_label.setText(
        f"Saved evidence: {len(tab._resolver.reviewed_static)} reviewed-static trials · "
        f"{len(tab._resolver.shared_axes)} shared-axis artifacts"
    )
    tab._refresh_scope_choices()
    tab._refresh_family_choices()
    # Populate dynamic options, then restore exact user selections a second time.
    restore_controls(tab, active_controls(payload["settings"]["imu_comparison"], "imu_comparison"))
    tab._manifest = (prepared.comparison_manifest if prepared is not None else
                     restore_comparison_manifest(domain.get("comparison_manifest"), loaded, root))
    tab._inventory = None  # Re-lock runs against CURRENT source/code hashes, never stale READY.
    if tab._manifest is not None:
        tab.manifest_hash_label.setText(f"Saved manifest hash: {tab._manifest.manifest_sha256}")
        tab.preflight_label.setText(
            "Saved manifest restored · re-lock to verify current inputs before running"
        )
        tab.state_badge.setText("RESTORED · RE-LOCK BEFORE RUN")
    if tab._result is not None:
        tab._populate_result()
        tab._populate_figure_comparators()
    for name, hidden in domain.get("comparison_panel_hidden", {}).items():
        if name in ("setup_panel", "attempts_card"):
            getattr(tab, name).setHidden(bool(hidden))
    tab._update_actions()


@loading_stage("Preflight saved workspace and integrity checks")
def preflight_workspace(payload: dict, snapshot_dir: Path, *, prepared=None) -> None:
    """Decode all numerical artifacts before the controller replaces live tabs."""
    if prepared is not None:
        prepared.begin(snapshot_dir)
    if payload.get("settings_only"):
        if not isinstance(payload.get("settings"), dict):
            raise ValueError("Invalid settings-only session")
        from .run_selector import RunNames

        RunNames.validate(payload["settings"].get("_domain", {}).get("run_display_names", {}))
        methods = payload["settings"].get("_domain", {}).get("methods_study")
        if methods is not None:
            from .methods_session import validate_methods_state

            validate_methods_state(methods)
            if methods.get("session_evidence") is not None or methods.get("displayed_result_id") is not None:
                raise ValueError("Settings-only Methods template cannot carry evidence or an executed result")
        if prepared is not None:
            prepared.ready = True
        return
    if payload.get("schema") not in SUPPORTED_SCHEMAS:
        raise ValueError("Unsupported workspace session schema")
    root = Path(snapshot_dir)
    if not isinstance(payload.get("settings"), dict) or not isinstance(payload.get("domain"), dict):
        raise ValueError("Invalid workspace domain/settings")
    graph = _read_result_graph(_owned(root, payload["result_graph"]), payload["domain"], payload.get("video"))
    runs = graph["runs"]
    if not isinstance(runs, dict) or ("_history_catalogue" not in graph and any(
        not isinstance(value, RunResult) or value.run_id != key for key, value in runs.items()
    )):
        raise ValueError("Invalid saved run inventory")
    for identity in graph["ledger_ids"]:
        if runs[identity].mode is not RunMode.COMMITTED:
            raise ValueError("A preview cannot be restored as a committed ledger entry")
    for identity in [
        graph.get("current_id"),
        graph.get("publication_current_id"),
        graph.get("stage_k_run_id"),
        *graph.get("comparison_source_ids", ()),
        *(identity for _, identity in graph.get("publication_sources", ())),
    ]:
        if identity is not None and identity not in runs:
            raise ValueError("Saved result selection is absent from result inventory")
    geometry = graph.get("geometry")
    from cervical_imu_lab.services.tracking_library import validate_selections

    validate_selections(graph.get("processing_tracking_selections", {}))
    if graph.get("processing_video_geometry") is not None:
        from cervical_imu_lab.services.processing_geometry import restore_geometry, validate_video_mapping

        validate_video_mapping(restore_geometry(graph["processing_video_geometry"]))
    if geometry is not None:
        fields = dict(geometry["geometry"])
        fields["coordinates"] = tuple(SensorCoordinate(**row) for row in fields["coordinates"])
        checked_geometry = SensorGeometry(**fields)
        if (
            set(checked_geometry.sensor_ids) != {f"S{i}" for i in range(1, 9)}
            or checked_geometry.base_sensor_id != "S8"
        ):
            raise ValueError("Saved workbench geometry must contain S1–S8 with S8 as base")
        for key in ("source_kind", "cache_identity", "metadata", "hashes"):
            if key not in geometry:
                raise ValueError("Incomplete saved geometry provider")
    comparison_ids = set()
    comparison_results = {}
    from cervical_imu_lab.services.comparison_registry import comparison_execution_key

    identity_schema = payload["domain"].get("comparison_identity_schema")
    if identity_schema not in {None, "execution_receipt_v1"}:
        raise ValueError("Unsupported saved comparison execution identity schema")
    for row in payload.get("comparisons", []):
        result = load_comparison_bundle(_owned(root, row["artifact"]))
        comparison_results[row["id"]] = result
        if prepared is not None:
            prepared.comparisons[row["id"]] = result
        expected = comparison_execution_key(result) if identity_schema else result.manifest.run_id
        if row["id"] != expected:
            raise ValueError("Saved comparison identifier differs from its execution receipt")
        if row["id"] in comparison_ids:
            raise ValueError("Duplicate saved comparison identity")
        comparison_ids.add(row["id"])
        if not result.records:
            raise ValueError("Saved comparison has no attempt records")
    domain = payload["domain"]
    from cervical_imu_lab.persistence.methods_recovery import load_recovered_results

    comparison_results.update(load_recovered_results(root, comparison_results))
    if prepared is not None:
        prepared.comparisons.update(comparison_results)
    validate_retired_envelope(domain, root)
    _preflight_consolidated_state(domain)
    if domain.get("comparison_current_id") and domain["comparison_current_id"] not in comparison_ids:
        raise ValueError("Current comparison is missing from saved results")
    manifest = restore_comparison_manifest(
        domain.get("comparison_manifest"), comparison_results, root)
    if prepared is not None:
        prepared.comparison_manifest = manifest
    reviewed = None
    axes = []
    for row in domain.get("comparison_evidence", []):
        if row.get("artifact") and hash_file(_owned(root, row["artifact"])) != row["sha256"]:
            raise ValueError("Saved comparison evidence hash mismatch")
        if row.get("artifact"):
            if row["role"] == "reviewed_static":
                if reviewed is not None:
                    raise ValueError("Multiple reviewed-static artifacts in one saved comparison")
                reviewed = _owned(root, row["artifact"])
            elif row["role"] == "shared_axes":
                axes.append(_owned(root, row["artifact"]))
            else:
                raise ValueError("Unknown saved comparison evidence role")
    from cervical_imu_lab.estimation.corpus_comparison import ComparisonEvidenceResolver

    ComparisonEvidenceResolver.from_json_files(reviewed_static_path=reviewed, shared_axes_paths=tuple(axes))
    from .video_source_sessions import read_retained

    read_retained(payload.get("video", {}).get("retained_video_sources", {}), root)
    video_graph = load_video_results(payload.get("video", {}), root,
                                     validate_shared=prepared is None)
    if prepared is not None:
        from cervical_imu_lab.services.shared_video_registry import SharedVideoRegistry

        shared = load_shared_video_state(payload.get("video", {}), root)
        if shared is not None:
            prepared.video_registry = SharedVideoRegistry.prepare_restore(shared)
        prepared.graph, prepared.domain = graph, domain
        prepared.video_graph = video_graph
        prepared.ready = True


def _preflight_consolidated_state(domain):
    """Validate new typed state before replacing any live workspace.

    Missing sources remain representable; malformed identities and future schemas
    are errors, not an excuse to silently reinterpret a saved view.
    """
    from cervical_imu_lab.services.analysis_catalogue import FIGURE_HOMES
    from cervical_imu_lab.services.analysis_selection import AnalysisSpecification

    from .run_selector import RunNames

    RunNames.validate(domain.get("run_display_names", {}))
    from cervical_imu_lab.services.calibration_review import CalibrationReviewStore
    from cervical_imu_lab.services.scientific_figures import FIGURE_CATALOG

    def mapping(value, name):
        if not isinstance(value, Mapping):
            raise ValueError(f"Invalid saved {name}")
        return value

    def digest(value):
        if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
            raise ValueError("Invalid saved source digest")

    def source_ref(value, kind):
        if value is None:
            return
        mapping(value, "source reference")
        if value.get("kind") != kind or not isinstance(value.get("id"), str) or not value["id"]:
            raise ValueError("Invalid saved typed source reference")
        digest(value.get("sha256"))
        if "execution_sha256" in value:
            if kind != "comparison":
                raise ValueError("Execution receipt is only valid for comparison sources")
            digest(value["execution_sha256"])

    if "consolidation_schema" in domain and domain["consolidation_schema"] != 1:
        raise ValueError("Unsupported consolidated workspace schema")
    if "calibration_reviews" in domain:
        CalibrationReviewStore.from_dict(mapping(domain["calibration_reviews"], "calibration reviews"))
    views = mapping(domain.get("consolidated_views", {}), "consolidated views")
    if "timing_sensitivity" in domain:
        from cervical_imu_lab.services.timing_sensitivity import validate_state
        validate_state(domain["timing_sensitivity"])
    if "methods_study" in views:
        from .methods_session import validate_methods_state

        validate_methods_state(views["methods_study"])
    for key, maximum in (("data_qc_view", 1), ("methods_view", 3), ("sessions_view", 3)):
        if key in views and (type(views[key]) is not int or not 0 <= views[key] <= maximum):
            raise ValueError(f"Invalid saved view index: {key}")
    figure_ids = {item.figure_id for item in FIGURE_CATALOG}
    analysis = views.get("analysis")
    if analysis is not None:
        mapping(analysis, "Analysis view")
        from cervical_imu_lab.services.analysis_state_compatibility import active_analysis_state

        analysis = active_analysis_state(analysis)
        if analysis.get("schema") != "cervical_imu_lab.analysis_workspace.v1":
            raise ValueError("Unsupported Analysis workspace schema")
        if analysis.get("view") not in {*FIGURE_HOMES, "supplementary"}:
            raise ValueError("Unknown Analysis view")
        if "supplementary" in analysis:
            from cervical_imu_lab.services.analysis_supplementary import FIGURES
            from cervical_imu_lab.services.sensitivity_views import SensitivitySummary

            supplementary = mapping(analysis["supplementary"], "Supplementary view")
            if supplementary.get("figure_id") not in FIGURES:
                raise ValueError("Unknown Supplementary figure")
            SensitivitySummary(supplementary.get("summary"))
        if analysis.get("mode") not in {"interactive", "scientific"}:
            raise ValueError("Unknown Analysis numerical policy")
        for name in ("cohort_trial_ids", "visible_trial_ids"):
            value = analysis.get(name)
            if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
                raise ValueError("Invalid Analysis trial selection")
        if analysis.get("source_sha256") is not None:
            digest(analysis["source_sha256"])
        for figure in mapping(analysis.get("figure_choices", {}), "Analysis figure choices").values():
            if figure not in figure_ids:
                raise ValueError("Unknown saved Analysis figure")
        if analysis.get("preview"):
            preview = mapping(analysis["preview"], "Analysis preview")
            AnalysisSpecification.from_dict(preview.get("analysis_specification", {}))
@loading_stage("Restore saved workspace")
def restore_workspace(window, payload: dict, snapshot_dir: Path, *, prepared=None,
                      replay_comparisons=True) -> list[str]:
    """Batch Video projections while inventories and exact selections are restored."""
    window._retired_workspace = RetiredWorkspace(
        payload, prepared.graph if prepared is not None else None, snapshot_dir
    )
    if prepared is not None:
        prepared.require_verified(snapshot_dir)
        if prepared.metadata_only:
            from .deferred_workspace import install_metadata
            return install_metadata(window, payload, snapshot_dir, prepared)
    if not payload.get("settings_only"):
        window.analysis_workspace.supplementary.restore_artifacts(
            snapshot_dir, payload.get("domain", {}).get("supplementary_artifacts"))
    tab = window.video_tracking_tab
    previous = getattr(tab, "_defer_comparison_refresh", False)
    previous_evidence = getattr(tab, "_restoring_shared_evidence", False)
    tab._defer_comparison_refresh = True
    tab._restoring_shared_evidence = True
    try:
        warnings = _restore_workspace(window, payload, snapshot_dir, prepared=prepared,
                                      replay_comparisons=replay_comparisons)
        from .video_session_sources import sync_session_sources

        sync_session_sources(tab)
        tab._defer_comparison_refresh = previous
        if not previous and getattr(tab, "_comparison_refresh_pending", False):
            loading_call("Restore final read-only Video comparison views", tab._refresh_comparison)
        window.algorithm_tab.geometry_controls.tracking_library.set_suspended(False)
        return warnings
    finally:
        tab._defer_comparison_refresh = previous
        tab._restoring_shared_evidence = previous_evidence


def _restore_workspace(window, payload: dict, snapshot_dir: Path, *, prepared=None,
                       replay_comparisons=True) -> list[str]:
    """Restore onto fresh tabs. Caller blocks window signals and owns rollback."""
    if payload.get("settings_only"):
        warnings = []
        for key, attr in TAB_ATTRIBUTES.items():
            warnings.extend(restore_controls(getattr(window, attr), active_controls(payload["settings"].get(key, {}), key)))
        domain = payload["settings"].get("_domain", {})
        window.chrome.restore_names(domain.get("run_display_names", {}))
        if "selected_trials" in domain:
            window._selected_trials = tuple(domain["selected_trials"])
            window.project_tab.trial_model._included = set(window._selected_trials)
        window.calibration_tab._request_mode = "not_requested"  # Template is not investigator review.
        if "methods_study" in domain:
            from .methods_session import restore_methods_view

            restore_methods_view(window, domain["methods_study"])
        _restore_geometry(window.adapter, None, warnings)
        window.algorithm_tab.geometry_controls.restore_available(None)
        window.algorithm_tab.geometry_controls.restore_tracking_selection({})
        window.algorithm_tab.geometry_controls.restore_fallback(False)
        window.algorithm_tab.video.restore_segments(
            payload["settings"].get("_processing_video_segments"), window.algorithm_tab.active_trial_id()
        )
        window.algorithm_tab._refresh_trial_display()
        window.clock.pause()
        window._preview_timer.stop()
        return warnings
    if payload.get("schema") not in SUPPORTED_SCHEMAS:
        raise ValueError("Unsupported workspace session schema")
    root = Path(snapshot_dir)
    warnings = []
    # These inventories depend on raw calibration scope and typed Methods
    # restoration, not just on the RUN list. Both legacy and consolidated
    # control paths may refer to the same widget; resolve each saved choice
    # only after all domain owners have populated it.
    late_widgets = (window.calibration_tab.sensor_selector,
                    window.imu_comparison_tab.scope_detail_combo)
    late_controls = []

    def restore_ready_controls(widget, state):
        owner = ("imu_comparison" if widget is window.imu_comparison_tab else
                 "methods" if widget is window.methods_workspace else "")
        state = active_controls(state, owner)
        inventory = control_inventory(widget)
        ready, late = {}, {}
        for key, value in state.items():
            (late if inventory.get(key) in late_widgets else ready)[key] = value
        if late:
            late_controls.append((widget, late))
        return restore_controls(widget, ready)

    graph = (prepared.graph if prepared is not None else
             loading_call("Decode active RUNs and history descriptors", _read_result_graph,
                          _owned(root, payload["result_graph"]), payload["domain"], payload.get("video")))
    domain = prepared.domain if prepared is not None else payload["domain"]
    window._retired_workspace = RetiredWorkspace(payload, graph, root)
    window.chrome.restore_names(domain.get("run_display_names", {}))
    _restore_geometry(window.adapter, graph.get("geometry"), warnings)
    window.algorithm_tab.geometry_controls.restore_available(graph.get("processing_video_geometry"))
    window.algorithm_tab.geometry_controls.restore_tracking_selection(
        graph.get("processing_tracking_selections", {}))
    window.algorithm_tab.geometry_controls.restore_fallback(
        graph.get("processing_allow_workbook_fallback", False))
    window._session_generated_evidence = []
    for row in domain.get("generated_evidence", []):
        if row.get("artifact"):
            window._session_generated_evidence.append(
                {**row, "resolved_artifact": str(_owned(root, row["artifact"]))}
            )
            if not Path(row["original_path"]).exists():
                warnings.append(
                    f"Generated evidence bytes retained in session; original dependency missing: "
                    f"{row['original_path']}. Campaign gates require re-verification."
                )
        elif row.get("warning"):
            warnings.append(f"{row['warning']}: {row['original_path']}")
    window._session_kept_preview_ids = set(graph.get("kept_preview_ids", []))
    window._session_run_catalogue = graph.get("_history_catalogue")
    window._session_history_bindings = {"ledger_ids": list(graph["ledger_ids"])}
    window._session_all_runs = {
        key: value
        for key, value in graph["runs"].items()
        if isinstance(value, RunResult) and (
            value.mode is RunMode.COMMITTED or key in window._session_kept_preview_ids)
    }
    loading_event("Restore RUN ledger and Processing views")
    ledger_items = [graph["runs"][identity] for identity in graph["ledger_ids"]
                    if isinstance(graph["runs"][identity], RunResult)]
    window.ledger = RunLedger(max_items=None)
    for result in ledger_items:
        window.ledger.commit(result)  # Rejects PREVIEW rather than silently promoting it.
    window.current_result = graph["runs"].get(graph["current_id"])
    for attr in ("runs_tab", "algorithm_tab"):
        getattr(window, attr).set_runs(window.ledger.values())
    if window.current_result is not None:
        for attr in ("project_tab", "calibration_tab", "algorithm_tab", "overlay_tab", "differences_tab"):
            getattr(window, attr).set_result(window.current_result)
        # Video binds only after the exact Analysis selection and annotation
        # branch selection are restored. Processing may show another RUN.
    for key, attr in TAB_ATTRIBUTES.items():
        # Source/run choices are not all populated yet; collect only the final
        # pass's unresolved choices after every domain inventory is installed.
        restore_controls(getattr(window, attr), active_controls(payload["settings"].get(key, {}), key))
    selected = tuple(domain.get("selected_trials", ()))
    available = {trial.trial_id for trial in window.adapter.trial_records()}
    missing = set(selected) - available
    if missing:
        warnings.append(
            "Selected trials are unavailable in the current corpus: " + ", ".join(sorted(missing))
        )
    window._selected_trials = selected
    window.project_tab.trial_model._included = set(selected) & available
    window.project_tab.table.selectRow(domain.get("project_active_row", 0))
    window.calibration_tab._request_mode = domain.get("calibration_request_mode", "not_requested")
    for trial, reference in domain.get("trial_sources", {}).items():
        _check_reference(reference, warnings, f"Trial {trial} source")
    _restore_comparison(window, payload, graph, root, warnings, prepared=prepared)
    warnings.extend(restore_video(window.video_tracking_tab, payload.get("video", {}), root,
                                  prepared=prepared))
    # Domain population may change dynamic lists and default plot selections.
    for key, attr in TAB_ATTRIBUTES.items():
        warnings.extend(restore_ready_controls(getattr(window, attr), payload["settings"].get(key, {})))
    # Containers moved, but their controls and exact sources are not positional
    # aliases. Populate complete inventories before restoring typed selections.
    consolidated = domain.get("consolidated_views", {})
    for key, widget in (("data_qc", window.data_qc_workspace), ("methods", window.methods_workspace)):
        warnings.extend(
            restore_ready_controls(widget, payload["settings"].get("_consolidated_controls", {}).get(key, {}))
        )
    legacy_calibration = {
        "request": domain.get("calibration_request_mode", "not_requested"),
        "window_s": [window.calibration_tab.start_s.value(), window.calibration_tab.end_s.value()],
    }
    window._sync_calibration_scope(restoring=True)
    if "calibration_reviews" in domain:
        window.calibration_tab.register_evidence_results(
            {key: value for key, value in graph["runs"].items() if isinstance(value, RunResult)})
        loading_call("Restore calibration reviews and bound diagnostics",
                     window.calibration_tab.restore_reviews, domain["calibration_reviews"])
        window._sync_calibration_scope(restoring=True)
        review = window.calibration_tab.current_review
        if review is not None and review.acceptance is not None:
            accepted = graph["runs"].get(review.acceptance.result_id)
            from cervical_imu_lab.services.run_result_bundle import run_result_semantic_sha256

            if (
                accepted is not None
                and run_result_semantic_sha256(accepted) == review.acceptance.result_sha256
            ):
                window.calibration_tab.set_result(accepted)
            else:
                warnings.append(
                    "Saved calibration acceptance source is unavailable or changed; no substitute was bound."
                )
    else:
        from cervical_imu_lab.services.calibration_review import configuration_sha256
        from cervical_imu_lab.persistence.hashing import canonicalize

        # Only an exact active result/context and matching source prove where a
        # legacy global request belongs. Otherwise retain it as unbound history.
        legacy = legacy_calibration
        candidate = window.current_result
        context = dict(candidate.context.get("calibration", {})) if candidate is not None else {}
        review = window.calibration_tab.current_review
        proven = (
            review is not None
            and candidate is not None
            and candidate.diagnostics.get("active_trial") == review.scope.trial_id
            and candidate.source_hashes.get(review.scope.trial_id) == review.scope.source_sha256
            and canonicalize({key: context.get(key) for key in legacy}) == canonicalize(legacy)
        )
        window.calibration_tab.migrate_legacy(
            legacy,
            proven_scope=review.scope if proven else None,
            config_sha256=configuration_sha256(candidate.parameters) if proven else None,
        )
    if "analysis" in consolidated:
        loading_call("Restore Analysis sources and selections", window.analysis_workspace.restore_state,
                     consolidated["analysis"], graph["runs"])
    elif window.current_result is not None:
        # Preserve legacy numerical policies/filters, but share the Analysis
        # cohort across all views rather than restoring full-result distributions.
        overlay, differences = window.overlay_tab, window.differences_tab
        window.analysis_workspace.restore_state(
            {
                "selected_run_id": window.current_result.run_id,
                "mode": "interactive",
                "distribution_scope": "cohort",
                "overlay": {
                    "series": overlay.series_filter.currentText(),
                    "direction": overlay.direction_filter.currentText(),
                    "alignment": overlay.alignment.currentText(),
                    "show_median": overlay.show_median.isChecked(),
                    "show_individual": overlay.show_individual.isChecked(),
                },
                "differences": {
                    "series": differences.series_filter.currentText(),
                    "direction": differences.direction_filter.currentText(),
                    "metric": differences.metric_combo.currentText(),
                    "pairwise_policy": "cross_group",
                },
            },
            graph["runs"],
        )
    if domain.get("timing_sensitivity"):
        window.methods_workspace.timing_sensitivity.restore_artifact(domain["timing_sensitivity"])
    window.data_qc_workspace.views.setCurrentIndex(consolidated.get("data_qc_view", 0))
    window.methods_workspace.restore_view(consolidated)
    # Legacy smoothing-tab index resolves to saved-run comparison. The removed
    # sweep feature is not reconstructed; its original artifacts remain intact.
    saved_sessions_view = consolidated.get("sessions_view", 0)
    # Old History/Settings indices now resolve to their controls in Overview.
    window.sessions_tab.views.setCurrentIndex(saved_sessions_view if saved_sessions_view < 2 else 0)
    context = window.algorithm_tab.video
    source = loading_call("Check Processing context video reference", _check_reference,
                          domain.get("context_video"), warnings, "Context video")
    context._switching_segment = True  # Preserve restored legacy bounds until migration below.
    if source:
        loading_call("Restore Processing context media", context.load_video, source)
    else:
        saved_source = domain.get("context_video")
        context._video_path = Path(saved_source["path"]) if saved_source else None
        context.source.setText(
            f"Video source: {context._video_path.name} · unavailable"
            if context._video_path else "Video source: not linked"
        )
        if context._player is not None:
            from PySide6.QtCore import QUrl

            context._player.setSource(QUrl())
    context._switching_segment = False
    loading_call("Restore Processing video segments", context.restore_segments,
                 payload["settings"].get("_processing_video_segments"),
                 window.algorithm_tab.active_trial_id(), load_source=source is not None)
    context.restore_saved_proxy(source, graph["context_proxy_time"], graph["context_proxy_angle"])
    playback = domain.get("playback", {})
    window.clock.pause()
    if not loading_call("Restore Processing trial display", window.algorithm_tab._refresh_trial_display):
        # This is a shared clock. An unavailable Processing trial must not erase
        # the saved playhead used by other workspaces; its own plot stays empty.
        window.clock.set_range(playback.get("minimum", 0), playback.get("maximum", 1))
    window.clock.set_speed(playback.get("speed", 1))
    window.clock.set_loop(playback.get("loop", True))
    loading_call("Restore shared playback position", window.clock.seek, playback.get("time", 0))
    loading_call("Restore Processing frame preview", window.algorithm_tab._update_frame, window.clock.time)
    loading_call("Restore saved overlay preview", window.overlay_tab._alignment_changed,
                 window.overlay_tab.alignment.currentText())
    loading_call("Restore saved differences preview", window.differences_tab._replot)
    selected_run = domain.get("runs_selected_id")
    if selected_run is not None:
        for row in range(window.runs_tab.run_model.rowCount()):
            if window.runs_tab.run_model.result_at(row).run_id == selected_run:
                window.runs_tab.table.selectRow(row)
                window.runs_tab._selected_run_changed(window.runs_tab.table.currentIndex(), None)
                break
    from .methods_session import migrate_legacy_methods_view, restore_methods_view

    if "methods_study" in consolidated:
        restore_methods_view(window, consolidated["methods_study"])
    else:
        warnings.extend(migrate_legacy_methods_view(window, payload))
    window.runs_tab._plot_sensitivity()
    window.methods_workspace.refresh_saved_comparison()
    for button_name, panel_name, label in (
        ("toggle_setup_button", "setup_panel", "setup"),
        ("toggle_attempts_button", "attempts_card", "attempts"),
    ):
        hidden = getattr(window.imu_comparison_tab, panel_name).isHidden()
        getattr(window.imu_comparison_tab, button_name).setText(f"{'Show' if hidden else 'Hide'} {label}")
    context._sync_time(window.clock.time)
    if context._player is not None:
        context._player.pause()
    interface = domain.get("interface", {})
    window.interface_scale.set_percent(interface.get("scale", 100))
    window.hide_top_bar_action.setChecked(interface.get("top_bar_hidden", False))
    window._set_top_bar_hidden(interface.get("top_bar_hidden", False))
    if interface.get("geometry"):
        window.restoreGeometry(QByteArray.fromHex(interface["geometry"].encode("ascii")))
    # Analysis source restoration can be signal-blocked. Video must follow that
    # exact selected RUN, never the separately restored latest Processing preview.
    loading_call("Bind final selected Analysis RUN to Video", window._sync_selected_run_context)
    previous_sensor = window.calibration_tab.sensor_selector.currentIndex()
    for widget, state in late_controls:
        warnings.extend(restore_controls(widget, state, clear_unavailable_choices=True,
                                         exact_combo_data=True))
    if window.calibration_tab.sensor_selector.currentIndex() != previous_sensor:
        window.calibration_tab._plot_raw()
    window._preview_timer.stop()
    window.algorithm_tab.video_overlay.retain_restored_verification()
    window.analysis_workspace._source_cache.retain_verification()
    return list(dict.fromkeys(warnings))
