"""Interactive views of exact saved Supplementary data, without loading studies."""

import json
from hashlib import sha256

from .generated_figure_artifact import prepare_artifact


def render_saved(artifact):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from cervical_imu_lab.estimation.comparison_figure_data import (
        COMPARISON_FIGURE_DATA_SCHEMA,
        ComparisonFigureData,
        ComparisonFigureId,
        ComparisonFigureProvenance,
        FigureDataState,
        FigureDisplayMode,
        FigureTable,
    )

    from .analysis_supplementary import FIGURES, SCHEMA
    from .comparison_figure_renderers import _DRAWERS, _add_footer, _figure_size
    from .figure_typography import apply_figure_typography
    from .timing_sensitivity import figure as timing_figure

    files = dict(artifact.files)
    if any(sha256(files[name]).hexdigest() != digest for name, digest in artifact.checksums):
        raise ValueError("Saved Supplementary checksum mismatch")
    spec, payload = (json.loads(files[name]) for name in ("specification.json", "data.json"))
    if (spec["schema"] != SCHEMA or spec["figure_id"] != artifact.figure_id
            or spec["data_sha256"] != sha256(files["data.json"]).hexdigest()):
        raise ValueError("Saved Supplementary data identity mismatch")
    if artifact.figure_id == "S4":
        fig = timing_figure(payload)
    else:
        if (payload["schema"] != COMPARISON_FIGURE_DATA_SCHEMA
                or payload["figure_id"] != FIGURES[artifact.figure_id][1]):
            raise ValueError("Saved Supplementary figure data mismatch")
        provenance = dict(payload["provenance"])
        provenance.update(
            trial_ids=tuple(provenance["trial_ids"]),
            source_digests=tuple((r["name"], r["sha256"]) for r in provenance["source_digests"]),
            code_identity=(provenance["code_identity"]["name"], provenance["code_identity"]["sha256"]),
            attempt_output_sha256=tuple(
                (r["attempt_id"], r["output_sha256"]) for r in provenance["attempt_output_sha256"]),
            selected_runs=tuple((r["run_id"], r["manifest_sha256"], r["bundle_sha256"],
                                 r["result_sha256"]) for r in provenance.get("selected_runs", [])),
        )
        data = ComparisonFigureData(
            ComparisonFigureId(payload["figure_id"]), payload["title"], FigureDataState(payload["state"]),
            payload["message"], FigureDisplayMode(payload["display_mode"]),
            tuple(payload["comparator_configuration_sha256"]), tuple(payload["unit_groups"]),
            tuple(FigureTable(**table) for table in payload["tables"]), tuple(payload["notes"]),
            ComparisonFigureProvenance(**provenance),
        )
        fig = Figure(figsize=_figure_size(data.figure_id), facecolor="white")
        FigureCanvasAgg(fig)
        _DRAWERS[data.figure_id](fig, data)
        _add_footer(fig, data)
    fig.suptitle(spec["title"])
    fig._analysis_figure_id = artifact.figure_id
    fig._analysis_style = spec.get("figure_style", "")
    apply_figure_typography(fig)
    return fig


def current_view_artifact(artifact, figure, view, cancel):
    """Create a separate export variant; never replace the saved publication artifact."""
    from .figure_view import apply_view

    files = dict(artifact.files)
    spec, data, selection = (json.loads(files[name]) for name in (
        "specification.json", "data.json", "selection.json"))
    apply_view(figure, view)
    spec["view_state"] = view
    selection.update(export_view="interactive", view_state=view,
                     saved_specification_sha256=sha256(files["specification.json"]).hexdigest())
    return prepare_artifact(artifact.figure_id, figure, spec, data, None, selection, cancel)
