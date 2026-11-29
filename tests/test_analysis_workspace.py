from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pytest

from cervical_imu_lab.services import PlaybackClock, TrialRecord
from cervical_imu_lab.services.models import EvidenceTier, RunMode, RunResult
from cervical_imu_lab.ui.analysis_workspace import FIGURE_HOMES, AnalysisWorkspace
from cervical_imu_lab.ui.tabs import DifferencesTab, OverlayTab


@pytest.fixture
def source():
    time = np.linspace(0.0, 1.0, 11)
    traces = {f"E1_{index}": index * 10 * time for index in range(1, 5)}
    summaries = {
        name: {
            "series": "E1",
            "direction": "E-to-F" if index < 3 else "F-to-E",
            "extension_to_flexion_phase_endpoint_deg": float(values[-1]),
        }
        for index, (name, values) in enumerate(traces.items(), 1)
    }
    return RunResult(
        generation_id=1,
        run_id="fixture-run",
        mode=RunMode.COMMITTED,
        evidence_tier=EvidenceTier.EXPLORATORY,
        algorithm_name="Fixture",
        algorithm_version="1",
        frame="body-relative external sensor centres",
        position_unit="mm",
        angle_unit="deg",
        time_s=time,
        positions=np.zeros((11, 8, 3)),
        orientations_deg=np.zeros((11, 8)),
        signal_series={},
        trial_series=traces,
        metrics={},
        diagnostics={"per_trial_summary": summaries},
        parameters={},
        arrays={"phase_fraction": time},
        source_hashes={"fixture": "a" * 64},
    )


@pytest.fixture
def workspace(qtbot, source):
    records = tuple(
        TrialRecord(name, "E1", summary["direction"], 1.0, 10.0)
        for name, summary in source.diagnostics["per_trial_summary"].items()
    )
    clock = PlaybackClock()
    overlay = OverlayTab(records, clock)
    differences = DifferencesTab(records)
    result = AnalysisWorkspace(overlay, differences, records, clock)
    qtbot.addWidget(result)
    result.resize(1400, 950)
    return result


def test_internal_views_source_registration_does_not_switch(workspace, source):
    assert [workspace.views.tabText(index) for index in range(workspace.views.count())] == [
        "Trajectories",
        "Distributions",
        "Repeatability",
        "Geometry",
        "Supplementary",
    ]
    assert workspace.overlay_tab.distributions_panel.parent() is workspace._pages["distributions"]
    workspace.register_result(source)
    assert workspace.result is None
    workspace.select_result(source.run_id)
    workspace.register_result(replace(source, run_id="second"))
    assert workspace.result is source
    assert workspace.current_specification().source_run_id == source.run_id
    assert not workspace.export_selected_button.isEnabled()


def test_restore_builds_selection_specification_once(workspace, source, monkeypatch):
    import cervical_imu_lab.ui.analysis_workspace as module

    original = module.make_analysis_specification
    calls = []

    def record(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "make_analysis_specification", record)
    workspace.restore_state({"selected_run_id": source.run_id}, {source.run_id: source})
    assert len(calls) == 1
    assert workspace.result is source
    assert workspace._cohort_ids == tuple(source.trial_series)


def test_single_saved_estimator_remains_selectable_inside_cohort_card(workspace, source):
    workspace.register_result(source, select=True)
    assert workspace.selection_card.isAncestorOf(workspace.estimator_selector)
    assert workspace.estimator_selector.isEnabled()
    assert workspace.estimator_selector.count() == 1
    assert workspace.estimator_selector.item(0).text() == "Causal VQF"
    assert "uncomputed" in workspace.estimator_selector.toolTip()
    # A single saved branch keeps the established scientific figure identity.
    assert workspace.current_specification().estimator_branch_ids == ()
    workspace.estimator_selector.set_all_checked(False)
    with pytest.raises(ValueError, match="at least one estimator"):
        workspace.current_specification()
    workspace._clear_source("No source")
    assert not workspace.estimator_selector.isEnabled()
    assert workspace.estimator_selector.count() == 0


def test_estimator_multiselect_is_third_column_after_visibility(workspace, source, qtbot, tmp_path):
    from PySide6.QtGui import QFont, QFontDatabase
    from PySide6.QtWidgets import QApplication

    from cervical_imu_lab.ui.style import workbench_stylesheet

    QFontDatabase.addApplicationFont("C:/Windows/Fonts/segoeui.ttf")
    QApplication.instance().setFont(QFont("Segoe UI", 9))
    workspace.setStyleSheet(workbench_stylesheet())
    workspace.register_result(source, select=True)
    workspace.show()
    qtbot.waitUntil(lambda: workspace.panel_preferences.ready)
    workspace.selection_card.set_collapsed(False)
    qtbot.wait(100)
    assert workspace.estimator_selector.isVisible()
    columns = workspace.selection_columns
    assert columns.count() == 5
    widgets = (workspace.cohort_list, workspace.visible_list, workspace.estimator_selector,
               workspace.figure_selector)
    for index, widget in enumerate(widgets):
        assert columns.itemAt(index).layout().itemAt(1).widget() is widget
    assert columns.itemAt(4).widget() is workspace.video_selection
    assert workspace.cohort_list.geometry().right() < workspace.visible_list.x()
    assert workspace.visible_list.geometry().right() < workspace.estimator_selector.x()
    workspace.selection_card.grab().save(str(tmp_path / "analysis-five-columns.png"))


def test_legacy_hidden_single_estimator_restores_primary_but_new_empty_selection_does_not(workspace, source):
    workspace.register_result(source, select=True)
    state = workspace.capture_state()
    state.pop("estimator_selector_schema")
    state["estimator_branch_ids"] = []
    workspace.restore_state(state, {source.run_id: source})
    assert workspace.estimator_selector.checked_data() == ("causal_vqf",)
    assert workspace.current_specification().estimator_branch_ids == ()
    state["estimator_selector_schema"] = 1
    workspace.restore_state(state, {source.run_id: source})
    assert workspace.estimator_selector.checked_data() == ()
    with pytest.raises(ValueError, match="at least one estimator"):
        workspace.current_specification()


def test_processing_preview_inventory_prunes_only_unselected_transients(workspace, source):
    first = replace(source, run_id="preview-first", mode=RunMode.PREVIEW)
    latest = replace(source, run_id="preview-latest", mode=RunMode.PREVIEW)
    workspace.register_processing_result(first)
    workspace.register_processing_result(latest)
    assert workspace.result is None
    assert set(workspace._runs) == {latest.run_id}
    assert set(workspace._digests) == {latest.run_id}
    assert workspace.source_selector.currentData() is None


def test_processing_preview_inventory_preserves_explicit_selected_and_kept(workspace, source):
    selected = replace(source, run_id="preview-selected", mode=RunMode.PREVIEW)
    kept = replace(source, run_id="preview-kept", mode=RunMode.PREVIEW)
    transient = replace(source, run_id="preview-transient", mode=RunMode.PREVIEW)
    latest = replace(source, run_id="preview-latest", mode=RunMode.PREVIEW)
    workspace.register_processing_result(selected)
    workspace.select_result(selected.run_id)
    workspace.register_processing_result(kept)
    workspace.register_processing_result(transient, kept_preview_ids=(kept.run_id,))
    workspace.register_processing_result(latest, kept_preview_ids=(kept.run_id,))
    assert workspace.result is selected
    assert set(workspace._runs) == {selected.run_id, kept.run_id, latest.run_id}
    assert workspace.source_selector.currentData()["id"] == selected.run_id
    assert workspace.current_specification().source_run_id == selected.run_id


def test_committed_result_and_selected_source_survive_preview_updates(workspace, source):
    workspace.register_result(source, select=True)
    first = replace(source, run_id="preview-first", mode=RunMode.PREVIEW)
    latest = replace(source, run_id="preview-latest", mode=RunMode.PREVIEW)
    workspace.register_processing_result(first)
    workspace.register_processing_result(latest)
    assert workspace.result is source
    assert set(workspace._runs) == {source.run_id, latest.run_id}
    committed = replace(source, run_id="second-committed")
    workspace.register_processing_result(committed)
    assert workspace.result is source
    assert set(workspace._runs) == {source.run_id, committed.run_id}


def test_visibility_does_not_change_loo_peers_and_numerical_review(workspace, source):
    workspace.register_result(source, select=True)
    names, baseline = workspace.differences_tab._loo_differences()
    review = workspace.numerical_review_state()
    workspace.set_selection(tuple(source.trial_series), tuple(source.trial_series)[:1])
    after_names, after = workspace.differences_tab._loo_differences()
    assert names == after_names
    np.testing.assert_array_equal(baseline, after)
    assert workspace.numerical_review_state() == review
    assert workspace.current_specification().visible_trial_ids == tuple(source.trial_series)[:1]


def test_exact_scientific_preview_and_direct_export(workspace, source, qtbot, tmp_path):
    workspace.register_result(source, select=True)
    workspace.set_selection(tuple(source.trial_series)[:2], tuple(source.trial_series)[:1])
    workspace.view_mode.setCurrentIndex(workspace.view_mode.findData("scientific"))
    assert workspace.refresh_scientific_preview()
    assert workspace._canvas is not None
    assert workspace.ready_for_review()[0]
    receipts = []
    workspace.exportCompleted.connect(receipts.append)
    assert workspace.export_selected_figure(directory=tmp_path)
    qtbot.waitUntil(lambda: workspace._preview_future is None, timeout=30000)
    assert len(receipts) == 1, workspace.figure_message.text()
    manifest = json.loads((receipts[0].directory / "manifest.json").read_text(encoding="utf-8"))
    entry = manifest["figures"][0]
    assert entry["figure_id"] == "comparison_angle_phase"
    selection = json.loads((receipts[0].directory / entry["directory"] / "selection.json").read_text(
        encoding="utf-8"))["analysis_specification"]
    assert selection == workspace.current_specification().canonical_payload()
    assert workspace.result is source
    workspace.overlay_tab.show_median.setChecked(False)
    assert workspace.ready_for_review()[0]
    assert not workspace.export_selected_figure(directory=tmp_path)


def test_all_scientific_homes_reachable_and_missing_source_reason(workspace, source):
    collected = []
    for home in FIGURE_HOMES:
        workspace.open_view(home)
        collected.extend(
            workspace.figure_combo.itemData(index) for index in range(workspace.figure_combo.count())
        )
    from cervical_imu_lab.services.analysis_catalogue import DEFAULT_FIGURES
    assert len(collected) == len(set(collected)) == len(DEFAULT_FIGURES)
    assert set(collected) == DEFAULT_FIGURES
    workspace.register_result(source, select=True)
    workspace.open_view("repeatability")
    workspace.view_mode.setCurrentIndex(workspace.view_mode.findData("scientific"))
    workspace.figure_combo.setCurrentIndex(workspace.figure_combo.findData("sensor_phase_heatmap"))
    assert not workspace.refresh_scientific_preview()
    assert "No per-sensor phase observations" in workspace.figure_message.text()


def test_native_time_and_dtw_fail_closed(workspace, source):
    workspace.register_result(source, select=True)
    workspace.overlay_tab.alignment.setCurrentText("Absolute time")
    assert not workspace.ready_for_review()[0]
    assert "no phase-as-seconds" in workspace.overlay_tab.alignment_note.text()
    workspace.view_mode.setCurrentIndex(workspace.view_mode.findData("scientific"))
    assert not workspace.refresh_scientific_preview()
    assert "normalized phase only" in workspace.figure_message.text()
    assert not workspace.overlay_tab.alignment.model().item(2).isEnabled()
    workspace.overlay_tab.alignment.setCurrentIndex(2)
    workspace.view_mode.setCurrentIndex(workspace.view_mode.findData("interactive"))
    assert not workspace.ready_for_review()[0]


def test_geometry_navigation_restore_and_missing_input(workspace, source, monkeypatch):
    workspace.register_result(source, select=True)
    workspace.open_view("geometry")
    assert workspace.view_mode.currentData() == "scientific"
    assert tuple(
        workspace.figure_combo.itemData(i) for i in range(workspace.figure_combo.count())
    ) == FIGURE_HOMES["geometry"]
    assert workspace.selected_figure_id == "geometry_retained_postures"
    assert not workspace.refresh_scientific_preview()
    assert "Geometry unavailable" in workspace.figure_message.text()
    state = json.loads(json.dumps(workspace.capture_state()))
    monkeypatch.setattr(workspace.service, "render", lambda *a, **k: pytest.fail("restore rendered"))
    workspace.restore_state(state, {source.run_id: source})
    assert workspace.current_view == "geometry"
    assert workspace.view_mode.currentData() == "scientific"
    assert workspace.selected_figure_id == "geometry_retained_postures"


def test_pairwise_labels_within_group_and_explicit_cross_group(workspace, source):
    workspace.register_result(source, select=True)
    differences = workspace.differences_tab
    differences.metric_combo.setCurrentText("Pairwise RMS profiles")
    assert differences.pairwise_table.rowCount() == 4
    assert differences.pairwise_table.horizontalHeaderItem(0).text() == "E1_1"
    assert differences.pairwise_table.item(0, 2).text() == "N/A"
    differences.pairwise_policy.setCurrentIndex(differences.pairwise_policy.findData("cross_group"))
    assert differences.pairwise_table.item(0, 2).text() != "N/A"
    assert not differences.mode.model().item(1).isEnabled()


def test_roundtrip_reproduces_exact_selection_without_render_jobs(workspace, source, monkeypatch):
    workspace.register_result(source, select=True)
    workspace.set_selection(tuple(source.trial_series)[:2])
    workspace.view_mode.setCurrentIndex(workspace.view_mode.findData("scientific"))
    assert workspace.refresh_scientific_preview()
    state = json.loads(json.dumps(workspace.capture_state()))
    expected = workspace.numerical_review_state()
    monkeypatch.setattr(
        workspace.service, "render", lambda *_args, **_kwargs: pytest.fail("restore rerendered")
    )
    workspace.restore_state(state, {source.run_id: source})
    assert workspace.numerical_review_state() == expected
    assert workspace.ready_for_review()[0]
    assert workspace._canvas is None
    assert not workspace.export_selected_button.isEnabled()


def test_legacy_distribution_uses_shared_cohort_and_changed_source_no_substitution(workspace, source):
    legacy = {"selected_run_id": source.run_id, "overlay": {"direction": "E-to-F"}}
    workspace.restore_state(legacy, {source.run_id: source})
    assert not hasattr(workspace, "distribution_scope")
    assert workspace.capture_state()["distribution_scope"] == "cohort"
    assert workspace.differences_tab.pairwise_policy.currentData() == "cross_group"
    state = workspace.capture_state()
    state["source_sha256"] = "0" * 64
    workspace.restore_state(state, {source.run_id: source, "second": replace(source, run_id="second")})
    assert workspace.result is None
    assert "hash changed" in workspace.scope_label.text()
    assert not workspace.ready_for_review()[0]
    assert workspace.capture_state() == state  # Unavailable references are not erased on the next save.
    workspace.select_result(source.run_id)
    assert workspace.capture_state()["source_sha256"] != "0" * 64


def test_all_analysis_views_share_cohort_including_distribution_observations(workspace, source):
    workspace.register_result(source, select=True)
    cohort = tuple(source.trial_series)[:2]
    workspace.set_selection(cohort, cohort[:1])
    for view in FIGURE_HOMES:
        workspace.open_view(view)
        specification = workspace.current_specification()
        assert specification.cohort_trial_ids == cohort
        assert specification.visible_trial_ids == cohort[:1]
        assert specification.scope == "declared_cohort"
    assert set(workspace.overlay_tab.result.trial_series) == set(cohort)
    assert "2 trial observations" in workspace.overlay_tab.endpoint_boxplot_note.text()
    assert not hasattr(workspace, "distribution_scope")


def test_legacy_full_result_preview_cannot_qualify_shared_cohort(workspace, source, monkeypatch):
    workspace.register_result(source, select=True)
    workspace.set_selection(tuple(source.trial_series)[:2])
    workspace.open_view("distributions")
    current = workspace.current_specification()
    old = replace(
        current,
        cohort_trial_ids=tuple(source.trial_series),
        visible_trial_ids=tuple(source.trial_series),
        scope="legacy_full_result",
    )
    state = workspace.capture_state()
    state["distribution_scope"] = "legacy_full_result"
    state["preview"] = {
        "figure_id": workspace.selected_figure_id,
        "analysis_specification": old.canonical_payload(),
        "analysis_sha256": old.sha256,
        "figure_data_sha256": "a" * 64,
    }
    state["scientific_numerical_state"] = workspace.numerical_review_state()
    state["scientific_numerical_state"]["specification"] = old.canonical_payload()
    state["scientific_numerical_state"]["specification"].pop("visible_trial_ids")
    monkeypatch.setattr(
        workspace.service, "render", lambda *_args, **_kwargs: pytest.fail("restore rendered")
    )
    workspace.restore_state(state, {source.run_id: source})
    assert workspace.current_specification() == current
    assert workspace.capture_state()["distribution_scope"] == "cohort"
    assert not workspace.export_selected_button.isEnabled()
    assert not workspace.ready_for_review()[0]
    assert workspace.capture_state()["preview"] is None


def test_analysis_preview_and_export_use_exact_declared_cohort(workspace, source, monkeypatch, qtbot, tmp_path):
    workspace.register_result(source, select=True)
    cohort = tuple(source.trial_series)[:2]
    workspace.set_selection(cohort)
    workspace.open_view("distributions")
    original = workspace.service.build_specification

    def checked(**kwargs):
        assert kwargs["capstone"] is None
        return original(**kwargs)

    monkeypatch.setattr(workspace.service, "build_specification", checked)
    assert workspace.refresh_scientific_preview()
    assert workspace.ready_for_review()[0]
    receipts = []
    workspace.exportCompleted.connect(receipts.append)
    assert workspace.export_selected_figure(directory=tmp_path)
    qtbot.waitUntil(lambda: workspace._preview_future is None, timeout=30000)
    assert len(receipts) == 1, workspace.figure_message.text()
    manifest = json.loads((receipts[0].directory / "manifest.json").read_text(encoding="utf-8"))
    folder = receipts[0].directory / manifest["figures"][0]["directory"]
    selection = json.loads((folder / "selection.json").read_text(encoding="utf-8"))["analysis_specification"]
    assert tuple(selection["cohort_trial_ids"]) == cohort
    assert selection["scope"] == "declared_cohort"


def test_preview_badge_removed_without_changing_export_gate(qtbot, source, tmp_path):
    from PySide6.QtWidgets import QLabel

    from cervical_imu_lab.services import ScientificExportService
    from cervical_imu_lab.ui.tabs import RunsTab

    runs = RunsTab()
    qtbot.addWidget(runs)
    assert not any(label.text() == "PREVIEWS ARE NOT EXPORTED" for label in runs.findChildren(QLabel))
    with pytest.raises(ValueError, match="commit a full run"):
        ScientificExportService().export_bundle(replace(source, mode=RunMode.PREVIEW), tmp_path)
