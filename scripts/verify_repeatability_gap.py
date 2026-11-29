"""Render the application A28-A31 implementation against frozen approved E1 data."""

import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from cervical_imu_lab.services.analysis_catalogue import FIGURE_NUMBERS, REPEATABILITY_GAP_FIGURES
from cervical_imu_lab.services.analysis_repeatability_gap import chord_angle_profile, matched_gaps
from cervical_imu_lab.services.analysis_repeatability_gap_rendering import draw_repeatability_gap
from shape_diagnostics import load_diagnostics


def main():
    root = Path(__file__).resolve().parents[1] / "artifacts"
    out = root / "repeatability_gap_implementation_20260922_final"
    out.mkdir(exist_ok=False)
    data = load_diagnostics(root / "shape_diagnostics_20260922/shape_diagnostics.zip")
    approved = json.loads((root / "repeatability_disagreement_20260922_final/results.json").read_text())
    profiles = {}
    for name, expected in approved["trials"].items():
        trial = data["trials"][name]
        p = {
            "series": "E1",
            "direction": "flexion" if expected["direction"].startswith("Flexion") else "extension",
            "sensor_ids": list(trial["sensor_ids"]),
            "imu_angle": [0] * 401,
        }
        for modality, key in (("imu", "A_robust"), ("video", "D")):
            points = np.asarray(trial["paths"][key])
            p[f"{modality}_ends"] = points[[0, -1]].tolist()
            p[f"{modality}_chord_angle_chronological"] = chord_angle_profile(
                trial["time_s"], points, 401
            ).tolist()
        profiles[name] = p
    for figure_id in REPEATABILITY_GAP_FIGURES:
        rows, excluded = matched_gaps(profiles, vector=figure_id.endswith("vector_gap"))
        assert not excluded and len(rows) == 7
        for row in rows:
            expected = approved["trials"][row["trial_id"]]
            if "rmse_difference_deg" in row:
                np.testing.assert_allclose(
                    row["rmse_difference_deg"], expected["rmse_difference_deg"], atol=1e-10
                )
            else:
                np.testing.assert_allclose(
                    row["sensor_gap_mm"], list(expected["sensor_gap_mm"].values()), atol=1e-10
                )
        payload = {
            "branches": {"causal_vqf": {"records": rows, "excluded": excluded}},
            "visible_trial_ids": list(profiles),
            "sensor_ids": list(p["sensor_ids"]),
        }
        fig = draw_repeatability_gap(Figure(), figure_id, payload)
        FigureCanvasAgg(fig).draw()
        fig.savefig(out / f"{FIGURE_NUMBERS[figure_id]}.png", dpi=120)
        fig.savefig(out / f"{FIGURE_NUMBERS[figure_id]}.svg")
        (out / f"{FIGURE_NUMBERS[figure_id]}.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        fig.clear()
    print(f"Verified 7 matched trials against approved prototype; rendered A28-A31: {out}")


if __name__ == "__main__":
    main()
