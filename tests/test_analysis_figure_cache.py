"""Cold session artwork is exact, portable, non-executable and source-lazy."""

import json
from dataclasses import replace
from datetime import UTC, datetime
from hashlib import sha256

import pytest
from test_analysis_workspace import source, workspace  # noqa: F401
from test_workspace_transaction import window  # noqa: F401

from cervical_imu_lab.services.analysis_figure_cache import INDEX, AnalysisFigureCache


def descriptor(source, digest):  # noqa: F811
    from cervical_imu_lab.persistence.session_history import RunHistoryDescriptor

    return RunHistoryDescriptor(
        run_id=source.run_id, generation_id=source.generation_id, completed_at=datetime.now(UTC),
        algorithm_name=source.algorithm_name, algorithm_version=source.algorithm_version,
        mode=source.mode, evidence_tier=source.evidence_tier, frame=source.frame,
        position_unit=source.position_unit, angle_unit=source.angle_unit,
        trial_ids=tuple(source.trial_series), warnings=(), artifact="unused.zip",
        artifact_sha256="a" * 64, size_bytes=1, uncompressed_bytes=1, bundle_sha256="b" * 64,
        publication_sha256=digest)


@pytest.fixture
def generated(workspace, source, tmp_path):  # noqa: F811
    workspace.register_result(source, select=True)
    assert workspace.refresh_scientific_preview(), workspace.figure_message.text()
    analysis = workspace.current_specification()
    state = workspace.capture_state()
    metadata = workspace.capture_artifacts(tmp_path)
    assert metadata["count"] == 1
    return workspace, analysis, state, metadata, tmp_path


def test_generated_before_export_and_cold_reopen_no_source_or_renderer(generated, source, qtbot, monkeypatch):  # noqa: F811
    old, analysis, state, metadata, root = generated
    state["preview"] = None  # Last displayed figure is not the identity authority.
    from cervical_imu_lab.services import PlaybackClock
    from cervical_imu_lab.ui.analysis_workspace import AnalysisWorkspace
    from cervical_imu_lab.ui.tabs import DifferencesTab, OverlayTab

    clock = PlaybackClock()
    records = tuple(old._trials.values())
    cold = AnalysisWorkspace(OverlayTab(records, clock), DifferencesTab(records), records, clock)
    qtbot.addWidget(cold)
    import cervical_imu_lab.ui.session_history_ui as history

    def forbidden(*args, **kwargs):
        pytest.fail("Cold artwork unexpectedly decoded or regenerated the RUN")

    monkeypatch.setattr(history, "resolve_entry", forbidden)
    monkeypatch.setattr(cold.service, "render", forbidden)
    monkeypatch.setattr(cold.service, "figure_data", forbidden)
    cold.restore_artifacts(root, metadata)
    cold.restore_state(state, {source.run_id: descriptor(source, analysis.source_sha256)}, defer_source=True)
    assert cold.result is None
    assert cold.current_specification() == analysis
    assert cold.start_scientific_preview()
    assert cold._artifact_preview and cold._canvas is None
    assert cold.figure_message.isHidden()
    assert "Saved generated artwork" in cold.interactive_preview_button.toolTip()
    assert cold.interactive_preview_button.isVisibleTo(cold.scientific_panel)
    assert cold.export_selected_button.isEnabled()
    assert not cold.use_view_button.isEnabled()
    assert cold.capture_state()["preview"]["analysis_specification"] == analysis.canonical_payload()
    # Limit batch to the one prepared figure: Generate all must be a byte reuse.
    for index in range(cold.figure_selector.count()):
        item = cold.figure_selector.item(index)
        from PySide6.QtCore import Qt
        item.setCheckState(Qt.CheckState.Checked if item.data(Qt.ItemDataRole.UserRole) ==
                          cold.selected_figure_id else Qt.CheckState.Unchecked)
    assert cold.generate_all_figures()
    assert cold._preview_future is None
    received = []
    cold.exportCompleted.connect(received.append)
    assert cold.export_all_figures(directory=root / "exports")
    qtbot.waitUntil(lambda: cold._preview_future is None, timeout=10000)
    assert received, cold.figure_message.text()
    manifest = json.loads((received[0].directory / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["figures"]) == 1
    entry = manifest["figures"][0]
    for name, digest in entry["sha256"].items():
        assert sha256((received[0].directory / entry["directory"] / name).read_bytes()).hexdigest() == digest
    assert cold.export_selected_figure(directory=root / "selected-export")
    qtbot.waitUntil(lambda: cold._preview_future is None, timeout=10000)
    assert len(received) == 2, cold.figure_message.text()
    selected_manifest = json.loads((received[1].directory / "manifest.json").read_text(encoding="utf-8"))
    assert len(selected_manifest["figures"]) == 1
    selected = selected_manifest["figures"][0]
    assert selected["sha256"] == entry["sha256"]
    for name in entry["sha256"]:
        assert (received[1].directory / selected["directory"] / name).read_bytes() == (
            received[0].directory / entry["directory"] / name
        ).read_bytes()
    assert cold.result is None and cold._canvas is None
    assert not cold.export_selected_figure(directory=root / "unavailable-current-view", use_current_view=True)
    assert not (root / "unavailable-current-view").exists()


def test_source_settings_connections_renderer_invalidation(generated, monkeypatch):
    _, analysis, _, metadata, root = generated
    store = AnalysisFigureCache()
    store.restore(root, metadata)
    fid = next(iter(store._records))[1]
    assert store.get(analysis, fid, True) is not None
    assert store.get(replace(analysis, source_sha256="0" * 64), fid, True) is None
    assert store.get(replace(analysis, visible_trial_ids=()), fid, True) is None
    assert store.get(analysis, fid, False) is None
    import cervical_imu_lab.services.analysis_figure_cache as module
    monkeypatch.setattr(module, "RENDERER_VERSION", "new-renderer")
    assert store.get(analysis, fid, True) is None


def test_force_generate_rebuilds_renderer_and_keeps_saved_assets_until_ready(generated, qtbot, monkeypatch):
    workspace, _, _, _, _ = generated  # noqa: F811
    from PySide6.QtCore import Qt

    selected = workspace.selected_figure_id
    for index in range(workspace.figure_selector.count()):
        item = workspace.figure_selector.item(index)
        item.setCheckState(Qt.CheckState.Checked if item.data(Qt.ItemDataRole.UserRole) == selected
                           else Qt.CheckState.Unchecked)
    calls = []
    original = workspace.service._render_base
    original_canvas_figure = next(iter(workspace._prepared_previews.values()))[0]

    def draw(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(workspace.service, "_render_base", draw)
    assert workspace.generate_all_figures()
    assert not calls
    assert workspace.generate_all_figures(force=True)
    assert workspace.has_saved_artifacts
    qtbot.waitUntil(lambda: workspace._preview_future is None, timeout=15000)
    assert len(calls) == 1, workspace.figure_message.text()
    assert workspace._canvas.figure is not original_canvas_figure


def test_changed_live_source_cannot_reuse_or_export_saved_artwork(generated, source, tmp_path):  # noqa: F811
    widget, _, _, _, _ = generated
    source.trial_series["E1_1"][1] += 1
    assert not widget.start_scientific_preview()
    assert "source changed" in widget.figure_message.text()
    assert not widget.export_all_figures(directory=tmp_path / "not-written")
    assert not (tmp_path / "not-written").exists()


def test_artifact_cache_rejects_style_changes_and_does_not_capture_exploratory_zoom(generated):
    workspace, analysis, _, _, _ = generated  # noqa: F811
    import matplotlib as mpl

    fid = workspace.selected_figure_id
    with mpl.rc_context({"lines.linewidth": 17}):
        assert workspace._figure_artifacts.get(analysis, fid, True) is None
    workspace._canvas.figure.axes[0].set_xlim(20, 40)
    workspace.paired_connections.setChecked(False)
    assert workspace.refresh_scientific_preview()
    cached = workspace._figure_artifacts.get(analysis, fid, False)
    spec = json.loads(dict(cached.artifact.files)["specification.json"])
    assert spec["view_state"]["axes"][0]["xlim"] == [0, 100]
    assert workspace._canvas.figure.axes[0].get_xlim() == (20, 40)


@pytest.mark.parametrize("mutation", ["checksum", "missing", "spec_provenance", "data_provenance"])
def test_corrupt_asset_rejected_but_original_data_not_touched(generated, mutation):
    _, analysis, _, metadata, root = generated
    payload = json.loads((root / INDEX).read_text(encoding="utf-8"))
    record = payload["records"][0]
    target = "data.json" if mutation == "data_provenance" else "specification.json"
    info = record["files"][target]
    path = root / info["path"]
    if mutation == "missing":
        path.unlink()
    else:
        value = json.loads(path.read_text(encoding="utf-8"))
        if mutation == "data_provenance":
            value = {"invented": 1}
        else:
            value["run_id"] = "other-run"
        content = json.dumps(value).encode()
        path.write_bytes(content)
        if mutation != "checksum":
            info.update(size=len(content), sha256=sha256(content).hexdigest())
            (root / INDEX).write_text(json.dumps(payload), encoding="utf-8")
    store = AnalysisFigureCache()
    store.restore(root, metadata)
    with pytest.raises(ValueError, match="missing|changed|checksum|provenance"):
        store.get(analysis, record["figure_id"], True)


@pytest.mark.parametrize("mutation", ["schema", "path", "duplicate_path", "spec_hash"])
def test_strict_cache_descriptors(generated, mutation):
    _, analysis, _, metadata, root = generated
    payload = json.loads((root / INDEX).read_text(encoding="utf-8"))
    record = payload["records"][0]
    if mutation == "schema":
        payload["schema"] = "unknown"
    elif mutation == "path":
        record["files"]["data.json"]["path"] = "../../outside.json"
    elif mutation == "duplicate_path":
        record["files"]["data.json"]["path"] = record["files"]["selection.json"]["path"]
    else:
        record["specification_sha256"] = "0" * 64
    (root / INDEX).write_text(json.dumps(payload), encoding="utf-8")
    store = AnalysisFigureCache()
    with pytest.raises(ValueError):
        store.restore(root, metadata)
        if mutation == "spec_hash":
            store.get(analysis, record["figure_id"], True)


def test_unopened_cache_survives_resave_and_index_does_not_read_assets(generated, monkeypatch, tmp_path):
    _, analysis, _, metadata, root = generated
    store = AnalysisFigureCache()
    store.restore(root, metadata)
    assert not store._loaded
    destination = root / "resave"
    next_metadata = store.capture(destination)
    reopened = AnalysisFigureCache()
    reopened.restore(destination, next_metadata)
    assert reopened.get(analysis, next(iter(reopened._records))[1], True)


def test_metadata_preview_identity_never_enables_handoff_or_review(generated, source, monkeypatch):  # noqa: F811
    widget, analysis, state, metadata, root = generated
    import cervical_imu_lab.ui.session_history_ui as history

    monkeypatch.setattr(history, "resolve_entry", lambda *_: pytest.fail("Metadata resolved a RUN"))
    widget._runs.clear()
    widget.restore_artifacts(root, metadata)
    widget.restore_state(state, {source.run_id: descriptor(source, analysis.source_sha256)},
                         defer_source=True)
    assert widget.result is None
    assert widget._preview_binding is not None
    assert not widget.export_selected_button.isEnabled()
    assert not widget.export_selected_figure()
    assert not widget.ready_for_review()[0]


def test_deferred_source_selection_requests_exact_new_identity(generated, source, monkeypatch):  # noqa: F811
    widget, analysis, state, metadata, root = generated
    from types import SimpleNamespace

    import cervical_imu_lab.ui.session_history_ui as history
    monkeypatch.setattr(history, "resolve_entry", lambda *_: pytest.fail("Selection loaded a RUN"))
    widget._runs.clear()
    original = descriptor(source, analysis.source_sha256)
    other = replace(original, run_id="new-explicit-run", publication_sha256="0" * 64)
    widget.restore_artifacts(root, metadata)
    widget.restore_state(state, {source.run_id: original, other.run_id: other}, defer_source=True)
    requested = []
    widget._deferred_workspace = SimpleNamespace(ready=lambda group: False,
        request=lambda group: requested.append((group, widget.capture_state())))
    widget.select_result(other.run_id)
    assert len(requested) == 1
    group, request = requested[0]
    assert group == "analysis"
    assert request["selected_run_id"] == other.run_id
    assert request["source_specification"]["source_run_id"] == other.run_id
    assert request["source_sha256"] == other.publication_sha256
    assert request["preview"] is None and request["scientific_numerical_state"] is None
    assert widget.result is None


def test_live_video_binding_change_invalidates_deferred_artwork(generated, source):  # noqa: F811
    widget, analysis, state, metadata, root = generated
    from types import SimpleNamespace

    widget._runs.clear()
    widget.restore_artifacts(root, metadata)
    widget.restore_state(state, {source.run_id: descriptor(source, analysis.source_sha256)},
                         defer_source=True)
    assert widget.start_scientific_preview()
    widget._paired_video_registry = SimpleNamespace(runs={source.run_id: {}},
        reference_input=lambda *_: {"unavailable_reason": "Explicitly invalidated binding"})
    widget._paired_video_changed()
    assert not widget._artifact_preview
    assert widget._preview_binding is None
    changed = widget.current_specification()
    assert changed.video_sources_sha256 != analysis.video_sources_sha256
    assert widget._figure_artifacts.get(changed, widget.selected_figure_id, True) is None


def test_real_partial_session_save_preserves_artwork_and_cached_only_choices(
    window, source, monkeypatch,  # noqa: F811
):
    from cervical_imu_lab.persistence.session_history import RunHistoryCatalogue

    w = window
    w.ledger.commit(source)
    w.current_result = source
    w.analysis_workspace.register_result(source, select=True)
    assert w.analysis_workspace.refresh_scientific_preview()
    original_analysis = w.analysis_workspace.current_specification()
    original_figure = w.analysis_workspace.selected_figure_id
    assert w.sessions.save()
    session_id = w.sessions.record["session_id"]
    before, original_root, _ = w.sessions.store.load_snapshot(session_id)
    original_files = {p.relative_to(original_root): p.read_bytes()
                      for p in original_root.rglob("*") if p.is_file()}

    monkeypatch.setattr(RunHistoryCatalogue, "resolve",
                        lambda *_: pytest.fail("Cached-only session operation loaded a numerical RUN"))
    assert w.sessions.open(session_id)
    owner = w._deferred_workspace
    assert not owner.ready("analysis") and w.analysis_workspace.result is None
    assert w.analysis_workspace.has_saved_artifacts
    assert w.analysis_workspace.start_scientific_preview()
    w.analysis_workspace.open_view("geometry")
    w.analysis_workspace.paired_connections.setChecked(False)
    assert w.sessions.save()
    after, next_root, _ = w.sessions.store.load_snapshot(session_id)
    saved_view = after["domain"]["consolidated_views"]["analysis"]
    assert saved_view["view"] == "geometry" and not saved_view["paired_connections"]
    assert saved_view["selected_run_id"] == source.run_id
    cache = AnalysisFigureCache()
    cache.restore(next_root, after["domain"]["analysis_figure_artifacts"])
    assert cache.get(original_analysis, original_figure, True)
    assert after["domain"]["analysis_figure_artifacts"] == before["domain"]["analysis_figure_artifacts"]
    assert {p.relative_to(original_root): p.read_bytes()
            for p in original_root.rglob("*") if p.is_file()} == original_files
