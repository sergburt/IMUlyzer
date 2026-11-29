"""Supplementary data parity, exact-source exports and no-rerun restoration."""
# ruff: noqa: F811

import json
from dataclasses import replace
from threading import Event

import pytest
from test_analysis_workspace import source, workspace  # noqa: F401
from test_imu_comparison_figures import _grid_dataset
from test_session_bindings import result, windows  # noqa: F401
from test_timing_sensitivity import generated

from cervical_imu_lab.services import analysis_supplementary as service
from cervical_imu_lab.services import methods_figures
from cervical_imu_lab.services.comparison_registry import comparison_execution_sha256
from cervical_imu_lab.ui.analysis_supplementary import SupplementaryPanel


@pytest.fixture(scope="module")
def artifacts():
    result = _grid_dataset().result
    timing = generated()
    return (
        result,
        timing,
        {
            key: service.prepare(key, timing if key == "S4" else result, "median_absolute", Event())
            for key in service.FIGURES
        },
    )


def test_supplementary_preserves_methods_data_and_exports_all_formats(artifacts):
    result, timing, outputs = artifacts
    for key, artifact in outputs.items():
        files = dict(artifact.files)
        assert set(files) == {
            "figure.png",
            "figure.svg",
            "figure.pdf",
            "data.json",
            "specification.json",
            "selection.json",
        }
        spec = json.loads(files["specification.json"])
        assert spec["figure_id"] == key
        actual = json.loads(files["data.json"])
        if key == "S4":
            assert actual == timing
        else:
            expected = methods_figures.figure_data(
                result,
                service.FIGURES[key][1],
                sensitivity_summary="median_absolute" if key == "S1" else None,
            )
            assert actual == json.loads(json.dumps(expected.to_dict()))
            assert spec["source"]["execution_sha256"] == comparison_execution_sha256(result)


def test_cache_roundtrip_without_methods_data_and_tamper_rejection(artifacts, tmp_path):
    cache = service.SupplementaryArtifacts()
    for artifact in artifacts[2].values():
        cache.remember(artifact)
    descriptor = cache.capture(tmp_path)
    restored = service.SupplementaryArtifacts()
    restored.restore(tmp_path, json.loads(json.dumps(descriptor)))
    assert not restored.loaded  # metadata-only opening
    for key, original in artifacts[2].items():
        assert dict(restored.get(key).files) == dict(original.files)
    (tmp_path / "analysis/supplementary/S1/figure.png").write_bytes(b"changed")
    restored.restore(tmp_path, descriptor)
    with pytest.raises(ValueError, match="size changed"):
        restored.get("S1")
    invalid = json.loads(json.dumps(descriptor))
    invalid["records"]["../../outside"] = invalid["records"].pop("S1")
    with pytest.raises(ValueError, match="inventory"):
        restored.restore(tmp_path, invalid)


def test_latest_is_retained_order_not_selected_or_best():
    first = _grid_dataset().result
    second = replace(first, runtime_seconds=first.runtime_seconds + 1)
    assert service.latest_parameter_result({"first": first, "second": second}) is second
    assert service.latest_parameter_result({}) is None
    with pytest.raises(ValueError, match="No saved timing"):
        service.prepare("S4", None, "median_absolute", Event())


@pytest.mark.parametrize("figure_id", list(service.FIGURES))
def test_interactive_uses_saved_data_without_methods_and_exports_separate_view(
    artifacts, figure_id, monkeypatch,
):
    from cervical_imu_lab.services.figure_view import capture_view
    from cervical_imu_lab.services.supplementary_interactive import current_view_artifact, render_saved

    artifact = artifacts[2][figure_id]
    original = dict(artifact.files)
    monkeypatch.setattr(methods_figures, "validated_data", lambda *a: pytest.fail("No live study lookup"))
    monkeypatch.setattr(service, "prepare", lambda *a: pytest.fail("No latest-source generation"))
    figure = render_saved(artifact)
    assert figure.axes
    figure.axes[0].set_xlim(10, 20)
    if figure.axes[0].lines:
        figure.axes[0].lines[0].set_visible(False)
    view = capture_view(figure)
    variant = current_view_artifact(artifact, figure, view, Event())
    assert capture_view(figure) == view
    files = dict(variant.files)
    assert files["data.json"] == original["data.json"]
    assert json.loads(files["specification.json"])["view_state"] == view
    assert json.loads(files["selection.json"])["export_view"] == "interactive"
    assert dict(artifact.files) == original
    assert files["figure.png"] != original["figure.png"]


def test_shared_supplementary_interactive_and_current_view_controls(
    workspace, artifacts, monkeypatch, qtbot, tmp_path,
):
    for artifact in artifacts[2].values():
        workspace.supplementary.artifacts.remember(artifact)
    panel = workspace.supplementary
    monkeypatch.setattr(panel, "_sources", lambda: pytest.fail("Must use selected saved artifact"))
    workspace.open_view("supplementary")
    panel.figure_combo.setCurrentIndex(panel.figure_combo.findData("S4"))
    workspace.set_figure_controls_visible(True)
    assert workspace.interactive_preview_button.isEnabled()
    assert not workspace.use_view_button.isEnabled()
    workspace.interactive_preview_button.click()
    assert not workspace.use_view_button.isEnabled()
    qtbot.waitUntil(lambda: not panel.busy, timeout=15000)
    assert panel.interactive_ready, panel.status.text()
    assert not panel._preview.toolbar.isHidden()
    assert workspace.use_view_button.isEnabled()
    assert not workspace.interactive_preview_button.isEnabled()
    panel._preview.canvas.figure.axes[0].set_xlim(-20, 20)
    receipts = []
    workspace.exportCompleted.connect(receipts.append)
    assert workspace.export_selected_figure(directory=tmp_path, use_current_view=True)
    qtbot.waitUntil(lambda: not panel.busy, timeout=15000)
    assert len(receipts) == 1, panel.status.text()
    spec_path = next(receipts[0].directory.rglob("specification.json"))
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    assert spec["view_state"]["axes"][0]["xlim"] == [-20, 20]
    assert panel.artifacts.get("S4") == artifacts[2]["S4"]
    receipts.clear()
    workspace.export_selected_figure(directory=tmp_path)
    qtbot.waitUntil(lambda: not panel.busy, timeout=15000)
    spec_path = next(receipts[0].directory.rglob("specification.json"))
    assert spec_path.read_bytes() == dict(artifacts[2]["S4"].files)["specification.json"]
    panel.figure_combo.setCurrentIndex(panel.figure_combo.findData("S1"))
    assert not panel.interactive_ready
    assert not workspace.use_view_button.isEnabled()
    assert workspace.interactive_preview_button.isEnabled()


def test_analysis_view_roundtrip_without_a_processing_source(workspace):
    workspace.open_view("supplementary")
    assert workspace.current_view == "supplementary"
    assert workspace.scientific_panel.isHidden()
    assert not workspace.selection_card.isHidden()
    assert workspace.shared_toolbar.parent() is workspace.supplementary
    assert workspace.supplementary.local_toolbar.isHidden()
    workspace.supplementary.figure_combo.setCurrentIndex(3)
    state = workspace.capture_state()
    workspace.open_view("explore")
    workspace.restore_state(state, {})
    assert workspace.current_view == "supplementary"
    assert workspace.supplementary.figure_combo.currentData() == "S4"
    workspace.open_view("geometry")
    assert not workspace.scientific_panel.isHidden()
    assert not workspace.selection_card.isHidden()
    assert workspace.shared_toolbar.parent() is workspace.scientific_panel


def test_source_reuse_respects_summary_and_evidence(artifacts):
    result, timing, outputs = artifacts
    assert service.matches_source(outputs["S1"], result, "median_absolute")
    assert not service.matches_source(outputs["S1"], result, "median_signed")
    assert service.matches_source(outputs["S2"], result, "median_signed")
    assert service.matches_source(outputs["S4"], timing, "median_signed")
    assert not service.matches_source(outputs["S1"], None, "median_absolute")
    changed = replace(result, runtime_seconds=result.runtime_seconds + 1)
    assert not service.matches_source(outputs["S1"], changed, "median_absolute")


@pytest.mark.parametrize("home", ["supplementary", "geometry"])
def test_shared_generate_all_includes_both_sources(workspace, source, artifacts, monkeypatch, qtbot, home):
    from concurrent.futures import Future

    from cervical_imu_lab.ui import analysis_preview_job

    workspace.register_result(source, select=True)
    workspace.open_view(home)
    calls = []
    pending = Future()

    class Executor:
        def submit(self, function, service_, result, requests, *args):
            calls.extend(fid for _, fid in requests)
            return pending

    monkeypatch.setattr(analysis_preview_job, "EXECUTOR", Executor())
    monkeypatch.setattr(workspace.supplementary, "_sources", lambda: artifacts[:2])
    for artifact in artifacts[2].values():
        workspace.supplementary.artifacts.remember(artifact)
    monkeypatch.setattr(service, "prepare", lambda *a: pytest.fail("Unchanged supplementary was regenerated"))
    assert workspace.generate_all_figures()
    assert set(calls) == set(workspace.figure_selector.checked_data())
    assert not workspace.regenerate_all_button.isEnabled()
    # Changing tabs must not cancel an all-groups job.
    workspace.open_view("explore" if home == "supplementary" else "supplementary")
    assert not workspace._preview_cancel.is_set()
    pending.set_result(({}, {}, 0.1))
    qtbot.waitUntil(lambda: workspace._all_generation_force is None, timeout=15000)
    assert "4 reused" in workspace.figure_message.text()
    assert workspace.generate_all_button.isEnabled()


def test_shared_force_and_selected_supplementary_generation(workspace, artifacts, monkeypatch, qtbot):
    workspace.open_view("supplementary")
    monkeypatch.setattr(workspace.supplementary, "_sources", lambda: artifacts[:2])
    calls = []

    def prepare(fid, *args):
        calls.append(fid)
        return artifacts[2][fid]

    monkeypatch.setattr(service, "prepare", prepare)
    for artifact in artifacts[2].values():
        workspace.supplementary.artifacts.remember(artifact)
    assert workspace.generate_all_figures(force=True)
    qtbot.waitUntil(lambda: workspace._all_generation_force is None, timeout=10000)
    assert calls == list(service.FIGURES)
    calls.clear()
    workspace.supplementary.figure_combo.setCurrentIndex(2)
    assert workspace.start_scientific_preview()
    qtbot.waitUntil(lambda: not workspace.supplementary.busy, timeout=10000)
    assert calls == ["S3"]


@pytest.mark.parametrize("processing", [False, True])
def test_shared_export_all_frozen_artwork(
    workspace, source, artifacts, monkeypatch, tmp_path, qtbot, processing,
):
    if processing:
        workspace.register_result(source, select=True)
        assert workspace.refresh_scientific_preview()
    for artifact in artifacts[2].values():
        workspace.supplementary.artifacts.remember(artifact)
    workspace.open_view("supplementary")
    monkeypatch.setattr(service, "prepare", lambda *a: pytest.fail("Export regenerated supplementary"))
    monkeypatch.setattr(workspace, "hydrate_source", lambda: pytest.fail("Export hydrated a source"))
    receipts = []
    workspace.exportCompleted.connect(receipts.append)
    assert workspace.export_all_figures(directory=tmp_path)
    qtbot.waitUntil(lambda: workspace._preview_future is None, timeout=10000)
    assert len(receipts) == 1, workspace.figure_message.text()
    manifest = json.loads((receipts[0].directory / "manifest.json").read_text())
    assert len(manifest["figures"]) == (5 if processing else 4)
    for entry in manifest["figures"]:
        if entry["figure_id"] in service.FIGURES:
            assert entry["directory"] == "Supplementary/" + entry["figure_id"]
            folder = receipts[0].directory / entry["directory"]
            for name, content in artifacts[2][entry["figure_id"]].files:
                assert (folder / name).read_bytes() == content
    assert workspace.export_selected_button.isEnabled()


@pytest.mark.parametrize("outcome", ["cancel", "failed", "unloaded"])
def test_shared_actions_recover_from_deferred_methods_failure(workspace, monkeypatch, outcome):
    class Deferred:
        states = {"methods": "loading"}

        def defer_action(self, group, callback):
            self.callback = callback
            return True

    manager = Deferred()
    monkeypatch.setattr(workspace, "_deferred_workspace", manager, raising=False)
    workspace.open_view("supplementary")
    assert workspace.generate_all_figures()
    assert workspace.supplementary.busy
    if outcome == "cancel":
        workspace.cancel_scientific_preview()
    else:
        manager.states["methods"] = outcome
    workspace.supplementary.poll()
    assert not workspace.supplementary.busy
    assert workspace._all_generation_force is None
    assert workspace.generate_all_button.isEnabled()
    manager.callback()  # A late hydration callback must not restart cancelled work.
    assert not workspace.supplementary.busy


def test_cancel_shared_batch_does_not_start_supplementary(workspace, source, monkeypatch):
    from concurrent.futures import Future

    from cervical_imu_lab.ui import analysis_preview_job

    pending = Future()

    class Executor:
        def submit(self, *args):
            return pending

    workspace.register_result(source, select=True)
    monkeypatch.setattr(analysis_preview_job, "EXECUTOR", Executor())
    monkeypatch.setattr(workspace.supplementary, "generate",
                        lambda *a, **k: pytest.fail("Cancelled chain resumed"))
    assert workspace.generate_all_figures()
    workspace.cancel_scientific_preview()
    pending.set_result(({}, {}, 0.1))
    workspace._finish_batch_job()
    assert workspace._all_generation_force is None
    assert workspace.generate_all_button.isEnabled()


def test_shared_toolbar_visible_in_supplementary(workspace, artifacts, qtbot, tmp_path):
    from PySide6.QtGui import QFont, QFontDatabase

    from cervical_imu_lab.ui.style import workbench_stylesheet

    QFontDatabase.addApplicationFont("C:/Windows/Fonts/segoeui.ttf")
    workspace.setFont(QFont("Segoe UI", 9))
    workspace.setStyleSheet(workbench_stylesheet())
    workspace.use_global_run_selector()
    workspace.supplementary.artifacts.remember(artifacts[2]["S1"])
    workspace.open_view("supplementary")
    workspace.show()
    qtbot.waitUntil(lambda: workspace.panel_preferences.ready)
    qtbot.wait(100)
    assert workspace.shared_toolbar.isVisible()
    assert workspace.generate_all_button.isVisible()
    assert workspace.regenerate_all_button.isVisible()
    assert workspace.export_all_button.isVisible()
    assert workspace.export_selected_button.isVisible()
    assert workspace.supplementary.figure_combo.isVisible()
    assert not workspace.figure_combo.isVisible()
    assert not workspace.supplementary.all_button.isVisible()
    assert not workspace.figure_message.isVisible()
    assert workspace.generate_all_button.parent() is workspace.shared_toolbar
    assert workspace.export_all_button.parent() is workspace.shared_toolbar
    assert workspace.grab().save(str(tmp_path / "shared-supplementary.png"))


def test_panel_generates_and_restores_without_estimation(qtbot, artifacts, monkeypatch, tmp_path):
    panel = SupplementaryPanel()
    qtbot.addWidget(panel)
    monkeypatch.setattr(panel, "_sources", lambda: artifacts[:2])
    calls = []

    def prepared(figure_id, result, summary, cancel, style=""):
        calls.append((figure_id, result))
        return artifacts[2][figure_id]

    monkeypatch.setattr(service, "prepare", prepared)
    panel.generate(True)
    qtbot.waitUntil(lambda: panel._future is None, timeout=10000)
    assert len(calls) == 4
    assert calls[-1][1] is artifacts[1]
    descriptor = panel.artifacts.capture(tmp_path / "session")
    state = panel.capture_state()
    monkeypatch.setattr(service, "prepare", lambda *a: pytest.fail("Restore rerendered a figure"))
    panel.restore_artifacts(tmp_path / "session", descriptor)
    panel.restore_state(state)
    panel.show_saved()
    assert panel._preview is not None
    panel.export(True, tmp_path / "exports")
    qtbot.waitUntil(lambda: panel._future is None, timeout=10000)
    roots = list((tmp_path / "exports").glob("Supplementary export*"))
    manifest = json.loads((roots[0] / "manifest.json").read_text(encoding="utf-8"))
    assert [row["figure_id"] for row in manifest["figures"]] == list(service.FIGURES)
    assert panel.shutdown()


@pytest.mark.parametrize("metadata_only", [False, True])
def test_workbench_save_reopen_preserves_supplementary_without_methods(
    windows, result, artifacts, tmp_path, monkeypatch, metadata_only
):
    from cervical_imu_lab.ui.session_bindings import (
        PreparedWorkspace,
        capture_workspace,
        preflight_workspace,
        restore_workspace,
    )
    from cervical_imu_lab.ui.session_widget_state import blocked_tree

    source = windows()
    source.ledger.commit(result)
    source.current_result = result
    source.analysis_workspace.register_result(result, select=True)
    source.analysis_workspace.open_view("supplementary")
    for artifact in artifacts[2].values():
        source.analysis_workspace.supplementary.artifacts.remember(artifact)
    root = tmp_path / "snapshot"
    root.mkdir()
    monkeypatch.setattr(service, "prepare", lambda *a: pytest.fail("Save/reopen rerendered a figure"))
    payload = capture_workspace(source, root)
    assert len(payload["domain"]["supplementary_artifacts"]["records"]) == 4
    prepared = PreparedWorkspace()
    if metadata_only:
        from cervical_imu_lab.persistence.session_history import RunHistoryCatalogue
        from cervical_imu_lab.ui.deferred_workspace import metadata_preflight

        metadata_preflight(payload, root, prepared)
        monkeypatch.setattr(RunHistoryCatalogue, "resolve",
                            lambda *a: pytest.fail("Supplementary browsing loaded Processing data"))
    else:
        preflight_workspace(payload, root, prepared=prepared)
    prepared.verify_files()
    target = windows()
    with blocked_tree(target):
        restore_workspace(target, payload, root, prepared=prepared)
    assert target.analysis_workspace.current_view == "supplementary"
    panel = target.analysis_workspace.supplementary
    assert len(panel.artifacts.records) == 4
    panel.show_saved()
    assert panel._preview is not None
    assert not getattr(target, "_session_comparison_results", {})
    if metadata_only:
        assert target.analysis_workspace.isEnabled()
        assert target.analysis_workspace.result is None
        new_root = tmp_path / "resaved"
        new_root.mkdir()
        saved = capture_workspace(target, new_root)
        assert saved["domain"]["supplementary_artifacts"] == payload["domain"]["supplementary_artifacts"]
