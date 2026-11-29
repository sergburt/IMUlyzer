"""Shared display reductions of saved overlap results; no geometry recalculation."""

import numpy as np

STATUS = (
    ("clear", "Clear", "#72b4a5"),
    ("projected_overlap_order_unknown", "Projected overlap", "#d16b44"),
    ("high_susceptibility_order_unknown", "High covered-edge fraction", "#a93843"),
    ("model_only_indeterminate", "Model-only / indeterminate", "#aa89bb"),
    ("missing", "Missing", "#929aa5"),
    ("raster_limit_indeterminate", "Raster limit / indeterminate", "#414957"),
)


def pair_heatmap_values(report, metric):
    """Saved duration; max measured covered fraction. Unknown stays NaN."""
    sensors = tuple(dict.fromkeys(sensor for pair in report.sensor_pairs for sensor in pair))
    indices = {sensor: index for index, sensor in enumerate(sensors)}
    values = np.full((len(sensors), len(sensors)), np.nan)
    summaries = {(item.sensor_a, item.sensor_b): item for item in report.trial_summaries}
    depths = None
    if metric == "depth":
        from .grading import measured_depths
        depths = measured_depths(report)
    for column, pair in enumerate(report.sensor_pairs):
        measured = report.measured_pair[:, column]
        value = np.nan
        if metric == "duration":
            summary = summaries.get(pair)
            if summary is not None and np.any(measured):
                value = summary.overlap_duration_s
        elif metric == "covered_edge":
            fractions = np.maximum(
                report.covered_edge_fraction_a[:, column], report.covered_edge_fraction_b[:, column]
            )
            finite = fractions[measured & np.isfinite(fractions)]
            if finite.size:
                value = float(np.max(finite))
        elif metric == "depth":
            column_depths = depths[:, column]
            finite = column_depths[np.isfinite(column_depths)]
            if finite.size:
                value = float(np.max(finite))
        else:
            raise ValueError(f"Unknown overlap display metric: {metric}")
        i, j = (indices[sensor] for sensor in pair)
        values[i, j] = values[j, i] = value
    return sensors, values
