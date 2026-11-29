"""Passive preservation of removed workspaces, without their UI or engines.

Historical fields retain their original names and bytes. Snapshot integrity is
verified by SessionStore and its private lease; preservation is not scientific
approval, and never resolves a report, RUN, generated figure, or external source.
"""

from pathlib import Path
import shutil


GROUPS = frozenset({"validation", "publication", "publications2"})
SETTINGS = frozenset({"stage_k", "stage14"})
VIEWS = frozenset({"publication", "publications2", "validation_report", "shape_diagnostics"})
DOMAIN = frozenset({
    "campaign_path", "campaign_summary", "k8_report", "validation_reports",
    "capstone", "publication_capstone_sources", "publication_preview",
    "publications2_artifact", "generated_evidence",
    "retired_workspace_draft",
    "shape_diagnostics_artifact",
})
GRAPH = frozenset({"publication_sources", "publication_current_id", "stage_k_run_id", "comparison_source_ids"})
METHODS_CONTROLS = frozenset({"source_combo", "toggle_source_button"})


def _retired_method_control(key):
    return (key in {f"comparison.{name}" for name in METHODS_CONTROLS}
            or key in {"timing_sensitivity.run_selector", "timing_sensitivity.branch"}
            or key.startswith("shape_diagnostics."))


def active_controls(state, owner):
    """Do not replay a retired Methods shortcut into a current widget."""
    if owner == "imu_comparison":
        return {key: value for key, value in state.items() if key not in METHODS_CONTROLS}
    if owner == "methods":
        return {key: value for key, value in state.items()
                if not _retired_method_control(key)}
    return state


def _merge(current, saved, keys):
    # These sections are never edited by the active application. Avoid deep
    # copying large legacy inline evidence during signature polling/capture.
    return {**current, **{key: saved[key] for key in keys if key in saved}}


class RetiredWorkspace:
    def __init__(self, payload, graph, root):
        self.payload, self.graph_state, self.root = payload, graph or {}, Path(root)

    def settings(self, current):
        saved = self.payload.get("settings", {})
        result = _merge(current, saved, SETTINGS)
        historical = {key: value for key, value in saved.get("imu_comparison", {}).items() if key in METHODS_CONTROLS}
        if historical:
            result["imu_comparison"] = {**result.get("imu_comparison", {}), **historical}
        historical = {key: value for key, value in saved.get("_consolidated_controls", {}).get("methods", {}).items()
                      if _retired_method_control(key)}
        if historical:
            controls = result.get("_consolidated_controls", {})
            result["_consolidated_controls"] = {**controls, "methods": {**controls.get("methods", {}), **historical}}
        return result

    def views(self, current):
        return _merge(current, self.payload.get("domain", {}).get("consolidated_views", {}), VIEWS)

    def domain(self, current):
        saved = self.payload.get("domain", {})
        result = _merge(current, saved, DOMAIN)
        if "source_card" in saved.get("comparison_panel_hidden", {}):
            result["comparison_panel_hidden"] = {**result.get("comparison_panel_hidden", {}),
                                                  "source_card": saved["comparison_panel_hidden"]["source_card"]}
        return result

    def graph(self, current):
        return _merge(current, self.graph_state, GRAPH)

    def retain_draft(self, draft):
        """Keep retired recovery intent separately from frozen evidence/approval."""
        settings = {key: value for key, value in draft.get("settings", {}).items() if key in SETTINGS}
        views = {key: value for key, value in draft.get("consolidated_views", {}).items() if key in VIEWS}
        if settings or views:
            domain = {**self.payload.get("domain", {}),
                      "retired_workspace_draft": {"settings": settings, "consolidated_views": views}}
            self.payload = {**self.payload, "domain": domain}

    def preserve_artifacts(self, target):
        """Eager legacy compatibility; indexed snapshots already carry files once."""
        target = Path(target).resolve()
        if target == self.root.resolve() or target.is_relative_to(self.root.resolve()):
            raise ValueError("Historical capture must not overwrite its source snapshot")
        fixed = {"workspace/publication_sources.zip", "workspace/publication_preview.png"}
        shape_artifact = self.payload.get("domain", {}).get("shape_diagnostics_artifact")
        if shape_artifact:
            fixed.add(shape_artifact)
        prefixes = ("workspace/publications2/", "workspace/validation_reports/", "workspace/generated_evidence/")
        for source in self.root.rglob("*"):
            relative = source.relative_to(self.root)
            if source.is_file() and (relative.as_posix() in fixed or relative.as_posix().startswith(prefixes)):
                destination = target / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)


def validate_retired_envelope(domain, root):
    """Validate owned declarations only; archived evidence is not executable state."""
    from .session_bindings import _owned

    publication = domain.get("consolidated_views", {}).get("publication")
    if publication is not None:
        if not isinstance(publication, dict):
            raise ValueError("Invalid archived Publication view")
        artifact = publication.get("auxiliary_sources_artifact")
        if artifact is not None:
            if artifact != "workspace/publication_sources.zip" or "auxiliary_sources" in publication:
                raise ValueError("Invalid archived Publication artifact declaration")
            _owned(root, artifact)
    for name in ("publication_preview", "publications2_artifact", "shape_diagnostics_artifact"):
        if domain.get(name):
            _owned(root, domain[name])
    for row in domain.get("generated_evidence", ()):
        if row.get("artifact"):
            _owned(root, row["artifact"])
