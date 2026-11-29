"""Explain the selected holder-centre uncertainty budget without changing tracks."""

import numpy as np

from cervical_imu_lab.video.shared_holder_uncertainty import mapped_center_uncertainty
from cervical_imu_lab.video.uncertainty import HolderUncertaintyBudget


def refresh(tab):
    tab._displayed_holder_uncertainty = None
    tab.uncertainty_diagnostic.setToolTip(
        "Median first-order estimates across mapped holders; partial uncertainty budget. "
        "Centre values are 2-D RMS localization uncertainty, not a confidence interval. "
        "Millimetres use nominal scale, not full S8-relative coordinate uncertainty. "
        "Local and shared contributions combine in quadrature per holder. Shared reference-line, "
        "height and offset errors remain correlated across holders; no division by √N. "
        "Unentered σ inputs are excluded, not known exactly. Tracking error, perspective, depth "
        "and timing are excluded; no independent accuracy claimed.")
    if not tab._profile_ready():
        tab.uncertainty_diagnostic.setText("Enter measured geometry and map holder edges for uncertainty.")
        return
    try:
        use_offsets = tab.geometry_assistance_checkbox.isChecked()
        budget = HolderUncertaintyBudget(
            endpoint_sigma_px=tab.endpoint_sigma_px.value(),
            edge_height_sigma_mm=tab.edge_height_sigma_mm.value(),
            center_offset_parallel_sigma_mm=tab.offset_parallel_sigma_mm.value(),
            center_offset_normal_sigma_mm=tab.offset_normal_sigma_mm.value())
        profile = tab.holder_profile()
        result = mapped_center_uncertainty(tab.holder_edges(), profile, budget,
                                           use_offsets=use_offsets)
        tab._displayed_holder_uncertainty = result
        inputs = [("H", budget.edge_height_sigma_mm)]
        if use_offsets:
            inputs.extend((("offset ∥", budget.center_offset_parallel_sigma_mm),
                           ("offset ⟂", budget.center_offset_normal_sigma_mm)))
        unknown = [label for label, value in inputs if value == 0.]
        def median(key):
            return float(np.median(result[key]))

        lines = [
            "Uncertainty (median; partial):",
            f"Scale (1σ): {median('scale_sigma_mm_per_px'):.4f} mm/px",
            f"Orientation (1σ): {median('orientation_sigma_deg'):.2f}°",
            f"{'Centre' if use_offsets else 'Midpoint'} (2-D RMS): "
            f"{median('center_rms_px'):.3f} px ≈ {median('center_rms_nominal_mm'):.3f} mm",
            f"Local contribution: {median('local_rms_nominal_mm'):.3f} mm",
            f"Shared contribution: {median('shared_rms_nominal_mm'):.3f} mm",
        ]
        if unknown:
            lines.append("Unknown σ (excluded): " + ", ".join(unknown))
        if result["linearization_warning"]:
            lines.append("Warning: large-error approximation may be unreliable.")
        tab.uncertainty_diagnostic.setText("\n".join(lines))
    except (TypeError, ValueError) as exc:
        tab.uncertainty_diagnostic.setText(f"Partial uncertainty unavailable: {exc}")
