import json
from dataclasses import replace

import numpy as np
import pytest
from test_analysis_selection import specification
from test_analysis_workspace import workspace as _analysis_workspace_fixture
from test_session_bindings import windows as _window_fixture
from test_stage14_publication import _demo_result
from test_video_workbench import _matched_tracking_tab, _matching_imu_result

from cervical_imu_lab.services.analysis_selection import AnalysisSpecification, make_analysis_specification
from cervical_imu_lab.services.estimator_branches import iter_estimator_branches, pack_estimator_branches
from cervical_imu_lab.services.scientific_figures import ScientificFigureService
from cervical_imu_lab.video.comparison import compare_angle_series
from cervical_imu_lab.video.run_binding import (
    export_branch_comparisons,
    match_comparison_masks,
    trial_reference,
)


@pytest.fixture
def packed():
    source = _demo_result()
    secondary = replace(
        source,
        algorithm_name="OfflineVQF",
        trial_series={name: value + 3 for name, value in source.trial_series.items()},
    )
    return pack_estimator_branches("causal_vqf", {"causal_vqf": source, "offline_vqf": secondary})


@pytest.fixture
def session_windows(qtbot, tmp_path):
    yield from _window_fixture.__wrapped__(qtbot, tmp_path)


def test_branch_specification_roundtrip_and_plot_export_data(packed):
    service = ScientificFigureService()
    ids = tuple(packed.trial_series)[:3]
    analysis = make_analysis_specification(
        packed,
        cohort_trial_ids=ids,
        visible_trial_ids=ids[:1],
        estimator_branch_ids=("causal_vqf", "offline_vqf"),
    )
    assert AnalysisSpecification.from_filters(analysis.to_filters()) == analysis
    spec = specification(service, packed, analysis)
    payload = service.figure_data(packed, spec.figure_id, filters=spec.filters)
    assert set(payload["branches"]) == {"causal_vqf", "offline_vqf"}
    assert payload["analysis_specification"]["cohort_trial_ids"] == list(ids)
    figure = service.render(packed, spec)
    assert len(figure.axes[0].lines) == 2
    assert not spec.scientific_contract_verified


def test_legacy_analysis_payload_hash_shape_is_unchanged(packed):
    spec = make_analysis_specification(packed)
    assert "estimator_branch_ids" not in spec.canonical_payload()
    assert AnalysisSpecification.from_dict(spec.canonical_payload()).sha256 == spec.sha256


@pytest.mark.parametrize("branch_id", ["causal_vqf", "offline_vqf"])
@pytest.mark.parametrize("figure_id", [
    "external_angle_overlay_total", "external_angle_overlay_flexion", "external_angle_overlay_extension",
    "trajectory_flexion", "phase_angle_repeatability", "endpoint_angle_combined",
])
def test_single_selected_branch_uses_original_detailed_renderer(packed, branch_id, figure_id, tmp_path):
    service = ScientificFigureService()
    ids = tuple(packed.trial_series)
    visible = ids[:2] if figure_id.startswith("external_angle_overlay_") else ids
    selection = make_analysis_specification(
        packed, cohort_trial_ids=ids, visible_trial_ids=visible, estimator_branch_ids=(branch_id,)
    )
    bound = specification(service, packed, selection, figure_id)
    actual = service.render(packed, bound)
    branch = iter_estimator_branches(packed)[branch_id]
    legacy = make_analysis_specification(branch, cohort_trial_ids=ids, visible_trial_ids=visible)
    expected = service.render(branch, specification(service, branch, legacy, figure_id))
    assert len(actual.axes) == len(expected.axes)
    for axis, original in zip(actual.axes, expected.axes, strict=True):
        assert axis.get_title() == original.get_title()
        assert "estimator branches" not in axis.get_title()
        assert len(axis.images) == len(original.images)
        assert len(axis.collections) == len(original.collections)
        assert len(axis.lines) == len(original.lines)
        for line, old in zip(axis.lines, original.lines, strict=True):
            np.testing.assert_array_equal(line.get_xydata(), old.get_xydata())
            assert (line.get_color(), line.get_linestyle(), line.get_linewidth(), line.get_visible()) == (
                old.get_color(), old.get_linestyle(), old.get_linewidth(), old.get_visible()
            )
        for collection, old in zip(axis.collections, original.collections, strict=True):
            np.testing.assert_array_equal(collection.get_offsets(), old.get_offsets())
            assert len(collection.get_paths()) == len(old.get_paths())
            for path, old_path in zip(collection.get_paths(), old.get_paths(), strict=True):
                np.testing.assert_array_equal(path.vertices, old_path.vertices)
    if figure_id.startswith("external_angle_overlay_"):
        labels = [text.get_text() for text in actual.axes[0].get_legend().get_texts()]
        assert "pooled median" in labels
        assert actual.axes[0].collections  # Original IQR band, computed from the full cohort.
    payload = service.figure_data(packed, figure_id, filters=bound.filters)
    assert tuple(payload["branches"]) == (branch_id,)
    assert bound.result_sha256 == selection.source_sha256
    assert not bound.scientific_contract_verified  # Styling does not promote evidence qualification.
    if branch_id == "causal_vqf" and figure_id == "external_angle_overlay_flexion":
        actual.savefig(tmp_path / "single-estimator-detailed.png", dpi=110)
    actual.clear()
    expected.clear()


def test_analysis_no_unchecked_primary_substitution_and_exact_branch_restore(qtbot, packed):
    from PySide6.QtCore import Qt

    workspace = _analysis_workspace_fixture.__wrapped__(qtbot, packed)
    workspace.register_result(packed, select=True)
    cohort = workspace.current_specification().cohort_trial_ids
    workspace.estimator_selector.set_all_checked(False)
    with pytest.raises(ValueError, match="at least one estimator"):
        workspace.current_specification()
    workspace.estimator_selector.item(1).setCheckState(Qt.CheckState.Checked)
    assert workspace.current_specification().estimator_branch_ids == ("offline_vqf",)
    state = workspace.capture_state()
    state["mode"] = "interactive"  # Old primary-only mode cannot display a multibranch RUN.
    restored = _analysis_workspace_fixture.__wrapped__(qtbot, packed)
    restored.restore_state(state, {packed.run_id: packed})
    assert restored.current_specification().estimator_branch_ids == ("offline_vqf",)
    assert restored.current_specification().cohort_trial_ids == cohort
    assert restored.view_mode.currentData() == "scientific"


def test_shared_agreement_masks_and_export(tmp_path):
    times = np.arange(6, dtype=float)
    first = compare_angle_series(times, times, times, times)
    second = compare_angle_series(times, np.array([np.nan, 2, 3, 4, 5, 6]), times, times)
    entries = {
        "causal_vqf": {"angle": first, "spatial": None, "orientation": None},
        "offline_vqf": {"angle": second, "spatial": None, "orientation": None},
    }
    match_comparison_masks(entries)
    assert entries["causal_vqf"]["angle"].summary.sample_count == 5
    np.testing.assert_array_equal(entries["causal_vqf"]["angle"].valid, entries["offline_vqf"]["angle"].valid)
    directory = export_branch_comparisons(tmp_path, {"run_id": "run-1"}, entries)
    payload = json.loads((directory / "comparison_manifest.json").read_text())
    assert payload["binding"]["run_id"] == "run-1"
    with np.load(directory / "offline_vqf.npz", allow_pickle=False) as arrays:
        np.testing.assert_array_equal(arrays["angle/valid"], entries["offline_vqf"]["angle"].valid)


def test_video_run_switch_preserves_tracking_rebinds_comparisons(qtbot, tmp_path):
    tab, _edges, trial = _matched_tracking_tab(qtbot, tmp_path, direction="F-to-E")
    source = _matching_imu_result(tab, trial)
    packed = pack_estimator_branches(
        "causal_vqf", {"causal_vqf": source, "offline_vqf": replace(source, algorithm_name="OfflineVQF")}
    )
    tracking = tab.tracking_result
    tab.set_imu_run(packed)
    assert tab.tracking_result is tracking
    assert set(tab._latest_branch_agreements) == {"causal_vqf", "offline_vqf"}
    assert tab._comparison_binding["run_id"] == packed.run_id
    tab.set_imu_run(replace(packed, run_id="different-run"))
    assert tab._comparison_binding["run_id"] == "different-run"
    assert tab.tracking_result is tracking
    tab.clear_imu_run()
    assert tab._comparison_binding is None
    assert not tab._latest_branch_agreements
    assert tab.tracking_result is tracking
    tab.shutdown()


def test_missing_native_trial_is_not_substituted(packed):
    assert trial_reference(packed, "not-retained") is None


def test_native_samples_used_even_for_active_trial(packed):
    trial = next(iter(packed.trial_series))
    native_time = np.linspace(0, 1, 7)
    enriched = replace(
        packed,
        diagnostics={**packed.diagnostics, "active_trial": trial},
        arrays={
            **packed.arrays,
            f"trial_native_time::{trial}": native_time,
            f"trial_native_positions_mm::{trial}": np.zeros((7, 8, 2)),
            f"trial_native_tangent_change_deg::{trial}": np.zeros((7, 8)),
        },
    )
    reference = trial_reference(enriched, trial)
    np.testing.assert_array_equal(reference.time_s, native_time)
    assert reference.diagnostics["video_comparison_sampling"] == "retained_native_trial_samples"


def test_same_run_refresh_preserves_video_branch_choice(qtbot, tmp_path):
    tab, _edges, trial = _matched_tracking_tab(qtbot, tmp_path, direction="F-to-E")
    source = _matching_imu_result(tab, trial)
    packed = pack_estimator_branches(
        "causal_vqf", {"causal_vqf": source, "offline_vqf": replace(source, algorithm_name="OfflineVQF")}
    )
    tab.set_imu_run(packed)
    from PySide6.QtCore import Qt

    tab.imu_estimator_selector.model().item(1).setCheckState(Qt.CheckState.Unchecked)
    tab.set_imu_run(packed)
    assert tab.imu_estimator_selector.checked_data() == ("causal_vqf",)
    tab.shutdown()


def test_cold_session_video_follows_selected_analysis_not_latest_processing(
    session_windows, packed, tmp_path
):
    from cervical_imu_lab.ui.session_bindings import capture_workspace, restore_workspace
    from cervical_imu_lab.ui.session_widget_state import blocked_tree

    source = session_windows()
    source.current_result = replace(packed, run_id="latest-processing")
    source.ledger.commit(packed)
    source.analysis_workspace.register_result(packed, select=True)
    source._session_all_runs = {packed.run_id: packed, source.current_result.run_id: source.current_result}
    directory = tmp_path / "snapshot"
    payload = capture_workspace(source, directory)
    target = session_windows()
    with blocked_tree(target):
        restore_workspace(target, payload, directory)
    assert target.current_result.run_id == "latest-processing"
    assert target.analysis_workspace.result.run_id == packed.run_id
    assert target.video_tracking_tab._imu_run.run_id == packed.run_id
