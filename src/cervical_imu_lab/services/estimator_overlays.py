"""Exact RUN branch overlays; cohort membership is never pooled across estimators."""

from __future__ import annotations

import numpy as np

from .analysis_selection import make_analysis_specification, project_result, result_semantic_sha256
from .endpoint_statistics import endpoint_observations
from .estimator_branches import iter_estimator_branches
from .repeatability_statistics import trial_endpoint_trajectories

BRANCH_LABELS = {
    "causal_vqf": "Causal VQF",
    "offline_vqf": "OfflineVQF",
    "complementary": "Complementary filter",
    "gyro_only": "Gyro-only negative control",
}
BRANCH_COLORS = {
    "causal_vqf": "#2563eb",
    "offline_vqf": "#0f766e",
    "complementary": "#ea580c",
    "gyro_only": "#9333ea",
}


def branch_figure_data(result, figure_id, analysis, service, *, filters=None):
    """Retain branch-specific renderer inputs and identities, never averaged estimators."""
    branches = iter_estimator_branches(result)
    outputs = {}
    for key in analysis.estimator_branch_ids:
        branch = branches[key]
        missing = set(analysis.cohort_trial_ids) - set(branch.trial_series)
        if missing:
            raise ValueError(
                f"{BRANCH_LABELS.get(key, key)} missing cohort trials: {', '.join(sorted(missing))}"
            )
        specification = make_analysis_specification(
            branch,
            cohort_trial_ids=analysis.cohort_trial_ids,
            visible_trial_ids=analysis.visible_trial_ids,
            statistics_policy=analysis.statistics_policy,
            time_basis=analysis.time_basis,
        )
        from .direction_sign import LEGACY, POLICY_KEY
        child_filters = {**specification.to_filters(), POLICY_KEY: (filters or {}).get(POLICY_KEY, LEGACY)}
        outputs[key] = {
            "result_sha256": result_semantic_sha256(branch),
            "label": BRANCH_LABELS.get(key, key),
            "data": service.figure_data(branch, figure_id, filters=child_filters),
        }
    return {
        "schema": "cervical_imu_lab.estimator_overlay.v1",
        "run_id": result.run_id,
        "figure_id": figure_id,
        "analysis_specification": analysis.canonical_payload(),
        "branches": outputs,
        "interpretation": "Estimator dependence, not accuracy; no pooled estimator statistics",
    }


def render_branch_figure(result, figure_id, analysis, service, *, filters=None):
    """Overlay curves; retain separate panels for other estimands without pooling."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    # Validate all branches before drawing a partial figure.
    branch_figure_data(result, figure_id, analysis, service, filters=filters)
    branches = iter_estimator_branches(result)
    overlay = figure_id.startswith(("external_angle_overlay_", "trajectory_"))
    columns = min(2, len(analysis.estimator_branch_ids))
    rows = (len(analysis.estimator_branch_ids) + columns - 1) // columns
    figure = Figure(figsize=(9, 5) if overlay else (9 * columns, 5 * rows))
    FigureCanvasAgg(figure)
    axis = figure.add_subplot(111) if overlay else None
    for index, key in enumerate(analysis.estimator_branch_ids):
        branch = branches[key]
        spec = make_analysis_specification(
            branch, cohort_trial_ids=analysis.cohort_trial_ids, visible_trial_ids=analysis.visible_trial_ids
        )
        branch = project_result(branch, spec)
        label, color = BRANCH_LABELS.get(key, key), BRANCH_COLORS.get(key, "#475569")
        if figure_id.startswith("external_angle_overlay_"):
            direction = None if figure_id.endswith("total") else figure_id.rsplit("_", 1)[1]
            observations = {item.trial_id: item for item in endpoint_observations(branch)}
            phase = 100 * np.asarray(
                branch.arrays.get("phase_fraction", np.linspace(0, 1, len(branch.time_s)))
            )
            first = True
            for trial_id in analysis.visible_trial_ids:
                item = observations.get(trial_id)
                if item is None or (direction and item.movement != direction):
                    continue
                axis.plot(
                    phase,
                    branch.trial_series[trial_id],
                    color=color,
                    alpha=0.65,
                    label=label if first else None,
                )
                first = False
            axis.set(xlabel="Normalized phase (%)", ylabel="External model-tangent angle (deg)")
        elif figure_id.startswith("trajectory_"):
            for item in trial_endpoint_trajectories(branch):
                if (
                    item.trial_id not in analysis.visible_trial_ids
                    or item.movement != figure_id.rsplit("_", 1)[1]
                ):
                    continue
                axis.plot(*item.start_positions_mm.T, color=color, linestyle="--", alpha=0.4)
                axis.plot(*item.end_positions_mm.T, color=color, label=f"{label} · {item.trial_id}")
            axis.set(xlabel="Anterior X (mm)", ylabel="Cranial Y (mm)", aspect="equal")
        else:
            from .scientific_figures import (
                APPROVED_DESIGNATIONS,
                APPROVED_EVIDENCE_CLASSES,
                APPROVED_INDEPENDENCE_DECLARATIONS,
                APPROVED_VIDEO_ROLES,
                CLEAN_INFERENTIAL_UNIT,
                REQUIRED_CLEAN_LIMITATIONS,
            )

            # Original typed statistical renderer remains authoritative. Panels
            # are separate figures' raster views; data export retains typed data.
            from .direction_sign import LEGACY, POLICY_KEY
            child_spec = service.build_specification(
                figure_id=figure_id,
                result=branches[key],
                capstone=None,
                video_role=APPROVED_VIDEO_ROLES[0],
                evidence_class=APPROVED_EVIDENCE_CLASSES[0],
                independence=APPROVED_INDEPENDENCE_DECLARATIONS[0],
                inferential_unit=CLEAN_INFERENTIAL_UNIT,
                designation=APPROVED_DESIGNATIONS[0],
                limitations=REQUIRED_CLEAN_LIMITATIONS,
                filters={**spec.to_filters(), POLICY_KEY: (filters or {}).get(POLICY_KEY, LEGACY)},
            )
            child = service.render(branches[key], child_spec)
            child.canvas.draw()
            panel = figure.add_subplot(rows, columns, index + 1)
            panel.imshow(np.asarray(child.canvas.buffer_rgba()))
            panel.set_title(label)
            panel.axis("off")
    if overlay:
        from .analysis_figure_labels import analysis_figure_label

        axis.set_title(
            analysis_figure_label(figure_id, service.definition(figure_id).title) + " · estimator branches"
        )
        if axis.get_legend_handles_labels()[0]:
            axis.legend(fontsize=7)
        axis.grid(alpha=0.15)
    figure.text(
        0.02,
        0.015,
        "Same trial cohort and frozen axes; estimator dependence is not accuracy. "
        "Solid=end, dashed=start for trajectory panels. No estimator pooling.",
        fontsize=7,
    )
    figure.tight_layout(rect=(0, 0.06, 1, 1))
    return figure
