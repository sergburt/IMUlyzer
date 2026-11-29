"""Joint image-centre covariance and the measured-holder UI wiring."""

from dataclasses import replace

import numpy as np
import pytest
from test_video_processing_handoff import mapped_tab as _mapped_tab

from cervical_imu_lab.ui import video_reference_edge
from cervical_imu_lab.video.models import HolderEdge, HolderGeometryProfile
from cervical_imu_lab.video.shared_holder_uncertainty import mapped_center_uncertainty
from cervical_imu_lab.video.uncertainty import HolderUncertaintyBudget

mapped_tab = _mapped_tab


def example(common=True, facing=-1):
    edges = (HolderEdge("S1", (10., 60.), (25., 30.)),
             HolderEdge("S2", (55., 70.), (48., 45.)))
    profile = HolderGeometryProfile("measured", 10., 2., 3., facing_sign=facing,
                                    reference_edge_length_px=40. if common else None)
    budget = HolderUncertaintyBudget(.08, .03, .02, .04)
    return edges, profile, budget


def exact_centres(inputs, common, facing):
    """Independent vectorized centre equation, also used for Monte Carlo draws."""
    endpoints = inputs[..., :8].reshape(*inputs.shape[:-1], 2, 2, 2)
    vector = endpoints[..., 1, :] - endpoints[..., 0, :]
    length = np.linalg.norm(vector, axis=-1)
    tangent = vector / length[..., None]
    normal = np.stack((-tangent[..., 1], tangent[..., 0]), axis=-1)
    reference = inputs[..., 8, None] if common else length
    height, a, b = (inputs[..., i, None, None] for i in (9, 10, 11))
    centres = endpoints.mean(axis=-2) + reference[..., None] / height * (
        a * tangent + facing * b * normal)
    return centres.reshape(*inputs.shape[:-1], 4)


def inputs_and_variances(edges, profile, budget):
    inputs = np.r_[np.array([e.endpoints_xy for e in edges]).ravel(),
                   profile.reference_edge_length_px or 40., profile.edge_height_mm,
                   profile.center_offset_parallel_mm, profile.center_offset_normal_mm]
    variances = np.r_[np.full(8, budget.endpoint_sigma_px**2), 2 * budget.endpoint_sigma_px**2,
                      budget.edge_height_sigma_mm**2, budget.center_offset_parallel_sigma_mm**2,
                      budget.center_offset_normal_sigma_mm**2]
    return inputs, variances


@pytest.mark.parametrize("common", [False, True])
@pytest.mark.parametrize("facing", [-1, 1])
def test_covariance_matches_independent_numerical_jacobian(common, facing):
    edges, profile, budget = example(common, facing)
    inputs, variances = inputs_and_variances(edges, profile, budget)
    step = np.eye(len(inputs)) * 1e-4
    jacobian = ((exact_centres(inputs + step, common, facing)
                 - exact_centres(inputs - step, common, facing)) / 2e-4).T
    expected = (jacobian * variances) @ jacobian.T
    result = mapped_center_uncertainty(edges, profile, budget)
    np.testing.assert_allclose(result["covariance_px2"], expected, rtol=1e-7, atol=1e-9)
    assert not result["independent_accuracy"]


@pytest.mark.parametrize("common", [False, True])
def test_joint_covariance_matches_monte_carlo(common):
    edges, profile, budget = example(common)
    inputs, variances = inputs_and_variances(edges, profile, budget)
    # L, H and both offsets are each ONE draw shared across holders.
    draws = np.random.default_rng(274).normal(inputs, np.sqrt(variances), (150_000, len(inputs)))
    measured = np.cov(exact_centres(draws, common, profile.facing_sign), rowvar=False)
    expected = mapped_center_uncertainty(edges, profile, budget)["covariance_px2"]
    np.testing.assert_allclose(measured, expected, rtol=.04, atol=.0002)


def test_common_errors_do_not_average_away_and_each_offset_contributes():
    edges, profile, _ = example()
    edges = (edges[0], replace(edges[0], sensor_id="S2"))
    for budget in (HolderUncertaintyBudget(0., .1, 0., 0.),
                   HolderUncertaintyBudget(0., 0., .1, 0.),
                   HolderUncertaintyBudget(0., 0., 0., .1)):
        result = mapped_center_uncertainty(edges, profile, budget)
        cov = result["covariance_px2"]
        assert np.trace(cov[:2, :2]) > 0
        mean_jacobian = np.tile(np.eye(2), (1, 2)) / 2
        np.testing.assert_allclose(mean_jacobian @ cov @ mean_jacobian.T, cov[:2, :2])
        off = mapped_center_uncertainty(edges, profile, budget, use_offsets=False)
        np.testing.assert_array_equal(off["covariance_px2"], np.zeros((4, 4)))


def test_missing_edges_and_invalid_selection_are_explicit():
    edges, profile, budget = example()
    result = mapped_center_uncertainty((edges[0], replace(edges[1], visible=False)), profile, budget)
    assert result["sensor_ids"] == ("S1",)
    with pytest.raises(ValueError, match="distinct visible"):
        mapped_center_uncertainty((), profile, budget)
    with pytest.raises(ValueError, match="distinct visible"):
        mapped_center_uncertainty((edges[0], edges[0]), profile, budget)
    result = mapped_center_uncertainty(edges, profile, replace(budget, edge_height_sigma_mm=2.))
    assert result["linearization_warning"]


def test_measured_holder_ui_removes_controls_and_explains_coordinates(mapped_tab):
    tab = mapped_tab
    assert tab.holder_pitch_mm.isHidden()
    assert tab.holder_symmetry_combo.isHidden()
    group = tab.offset_normal_mm.parentWidget()
    assert tab.geometry_assistance_checkbox.parentWidget() is group
    form = group.layout()
    assert form.indexOf(tab.geometry_assistance_checkbox) >= 0
    assert form.indexOf(tab.holder_pitch_mm) == -1
    assert form.indexOf(tab.holder_symmetry_combo) == -1
    assert not hasattr(tab, "holder_coordinate_note")
    assert "+Y down" in tab.facing_combo.toolTip()
    assert "not anatomical left/right" in tab.facing_combo.toolTip()
    assert tab.facing_combo.itemText(tab.facing_combo.findData(1)) == "Edge Right"
    assert tab.facing_combo.itemText(tab.facing_combo.findData(-1)) == "Edge Left"
    assert form.labelForField(tab.facing_combo).text() == "⟂ offset direction"
    from PySide6.QtWidgets import QLabel

    assert not any(label.text().startswith("H supplies") for label in group.findChildren(QLabel))


def test_both_offset_sigmas_update_live_shared_reference_display(mapped_tab):
    tab = mapped_tab
    video_reference_edge.begin(tab)
    video_reference_edge.clicked(tab, (20., 20.))
    video_reference_edge.clicked(tab, (20., 60.))
    tab.endpoint_sigma_px.setValue(.1)
    assert tab._displayed_holder_uncertainty["uses_common_reference"]
    baseline = tab._displayed_holder_uncertainty["center_rms_px"].copy()
    assert "offset ∥" in tab.uncertainty_diagnostic.text()
    tab.offset_parallel_sigma_mm.setValue(.2)
    parallel = tab._displayed_holder_uncertainty["center_rms_px"].copy()
    assert np.all(parallel > baseline)
    tab.offset_normal_sigma_mm.setValue(.3)
    both = tab._displayed_holder_uncertainty["center_rms_px"].copy()
    assert np.all(both > parallel)
    tab.edge_height_sigma_mm.setValue(.1)
    assert np.all(tab._displayed_holder_uncertainty["center_rms_px"] > both)
    assert "Unknown σ" not in tab.uncertainty_diagnostic.text()
    assert "no division by √N" in tab.uncertainty_diagnostic.toolTip()
    lines = tab.uncertainty_diagnostic.text().splitlines()
    assert len(lines) == 6
    assert lines[0] == "Uncertainty (median; partial):"
    assert lines[1].startswith("Scale (1σ): ")
    assert lines[2].startswith("Orientation (1σ): ")
    assert lines[3].startswith("Centre (2-D RMS): ")
    assert lines[4].startswith("Local contribution: ")
    assert lines[5].startswith("Shared contribution: ")
    tab.geometry_assistance_checkbox.setChecked(False)
    assert "Midpoint (2-D RMS)" in tab.uncertainty_diagnostic.text()
    np.testing.assert_allclose(tab._displayed_holder_uncertainty["center_rms_px"], .1)
    tab.offset_parallel_sigma_mm.setValue(.8)
    tab.offset_normal_sigma_mm.setValue(.9)
    np.testing.assert_allclose(tab._displayed_holder_uncertainty["center_rms_px"], .1)


def test_shared_uncertainty_survives_setup_save_reopen(mapped_tab, tmp_path):
    tab = mapped_tab
    video_reference_edge.begin(tab)
    video_reference_edge.clicked(tab, (20., 20.))
    video_reference_edge.clicked(tab, (20., 60.))
    tab.edge_height_sigma_mm.setValue(.1)
    tab.offset_parallel_sigma_mm.setValue(.2)
    tab.offset_normal_sigma_mm.setValue(.3)
    expected = tab._displayed_holder_uncertainty["covariance_px2"].copy()
    path = tmp_path / "uncertainty.videosetup.json"
    tab.save_session(path)
    tab.offset_parallel_sigma_mm.setValue(.8)
    tab.geometry_assistance_checkbox.setChecked(False)
    tab.load_session(path)
    assert tab.geometry_assistance_checkbox.isChecked()
    assert tab.holder_pitch_mm.isHidden()
    assert tab.holder_symmetry_combo.isHidden()
    np.testing.assert_allclose(tab._displayed_holder_uncertainty["covariance_px2"], expected)
