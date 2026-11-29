"""Verified loading receipts and exact-source Analysis pregeneration."""

from dataclasses import replace
from queue import Queue
from threading import Event, get_ident

import numpy as np
import pytest
from PySide6.QtCore import QTimer
from test_analysis_workspace import source, workspace  # noqa: F401

from cervical_imu_lab.services import scientific_figures as publication
from cervical_imu_lab.services import scientific_identity
from cervical_imu_lab.services.analysis_selection import make_analysis_specification, result_semantic_sha256
from cervical_imu_lab.services.preview_snapshot import PreviewCache, source_stamp
from cervical_imu_lab.services.session_verification import (
    SessionVerificationCache,
    session_verification_scope,
)
from cervical_imu_lab.ui.analysis_preview_job import prepare_all_previews, prepare_preview
from cervical_imu_lab.ui.analysis_workspace import FIGURE_HOMES


def test_loaded_receipt_reused_by_immutable_copy_with_missingness(source, monkeypatch):  # noqa: F811
    source = replace(source, context={"nested": [{"values": [1, 2, None]}]})
    source.positions[2, 3, :] = np.nan
    cache = PreviewCache()
    with session_verification_scope() as loaded:
        expected = result_semantic_sha256(source)
        cache.retain_verification()
    # Detached receipt has neither a load dispatcher nor load cancellation.
    assert cache.receipts is not loaded
    monkeypatch.setattr(scientific_identity, "_uncached_result_sha256",
                        lambda *_: pytest.fail("Unchanged loaded source was serialized again"))
    with cache.source(source, expected, Event()) as frozen:
        assert result_semantic_sha256(frozen) == expected
        np.testing.assert_equal(frozen.positions, source.positions)
        with pytest.raises(ValueError):
            frozen.positions.setflags(write=True)
    source.context["nested"][0]["values"][0] = 9
    with pytest.raises(ValueError, match="changed source"):
        with cache.source(source, expected, Event()):
            pass


def test_sequence_equivalence_is_only_publication_contract():
    cache = SessionVerificationCache()
    for contract in ("stage14.figure_result.v1", "cervical_imu_lab.run_result_bundle.v1"):
        calls = []
        for value in ({"a": [1, {"b": [2]}]}, {"a": (1, {"b": (2,)})}):
            cache.digest(contract, value, lambda calls=calls: (calls.append(1), "digest")[1])
        assert len(calls) == (1 if contract == "stage14.figure_result.v1" else 2)


def test_batch_matches_individual_figures_and_prepares_source_once(source, monkeypatch):  # noqa: F811
    import cervical_imu_lab.services.preview_snapshot as module

    cache = PreviewCache()
    analysis = make_analysis_specification(source)
    ids = ("external_angle_overlay_total", "endpoint_angle_flexion")
    requests = [(analysis, name) for name in ids]
    stamps = []
    original = module.source_stamp
    monkeypatch.setattr(module, "source_stamp", lambda value: (stamps.append(1), original(value))[1])
    progress = Queue()
    service = publication.ScientificFigureService()
    completed, unavailable, _ = prepare_all_previews(
        service, source, requests, Event(), cache, progress, {})
    assert not unavailable
    assert len(stamps) == 3  # Before/after snapshot and final batch guard, not per figure.
    with monkeypatch.context() as patch:
        patch.setattr(service, "render", lambda *a, **k: pytest.fail("Unexpected render"))
        patch.setattr(service, "build_specification", lambda *a, **k: pytest.fail("Unexpected calculation"))
        reused, missing, _ = prepare_all_previews(
            service, source, requests, Event(), cache, Queue(), completed)
        assert not missing
        assert all(reused[key][0] is value[0] for key, value in completed.items())
    for analysis, name in requests:
        figure, spec = prepare_preview(service, source, analysis, name, Event())
        cached_figure, cached_spec = completed[(analysis.sha256, name)]
        assert cached_spec.sha256 == spec.sha256
        for expected_ax, actual_ax in zip(figure.axes, cached_figure.axes, strict=True):
            for expected, actual in zip(expected_ax.lines, actual_ax.lines, strict=True):
                np.testing.assert_equal(expected.get_xydata(), actual.get_xydata())
        figure.clear()
        cached_figure.clear()
    last = None
    while not progress.empty():
        last = progress.get_nowait()
    assert last[:2] == (2, 2)


def test_generate_all_retains_suite_and_selection_reuses_render(workspace, source, qtbot, monkeypatch):  # noqa: F811
    workspace.register_result(source, select=True)
    initial_stamp = source_stamp(source)
    assert workspace.generate_all_figures()
    assert not workspace.generate_all_figures()
    assert not workspace.generate_all_button.isEnabled()
    qtbot.waitUntil(lambda: workspace._preview_future is None, timeout=60000)
    assert workspace.figure_message.text().startswith("Completed")
    assert workspace.generation_progress.value() == len(workspace.figure_selector.checked_data())
    assert len(workspace._prepared_previews) > 4
    assert source_stamp(source) == initial_stamp
    monkeypatch.setattr(workspace.service, "render", lambda *a, **k: pytest.fail("Unnecessary rendering"))
    monkeypatch.setattr(workspace.service, "build_specification",
                        lambda *a, **k: pytest.fail("Unnecessary figure data calculation"))
    workspace.figure_combo.setCurrentIndex(1)
    qtbot.waitUntil(lambda: workspace._canvas is not None and workspace._preview_future is None,
                    timeout=10000)
    assert workspace._preview_binding["figure_id"] == workspace.selected_figure_id
    workspace.open_view("distributions")
    qtbot.waitUntil(lambda: workspace._canvas is not None and workspace._preview_future is None,
                    timeout=10000)
    assert workspace._preview_binding["figure_id"] == workspace.selected_figure_id
    # Same declared ID does not excuse a content mutation, even for a cached figure.
    source.trial_series["E1_1"][0] += 1
    assert not workspace.refresh_scientific_preview()
    assert "changed source" in workspace.figure_message.text()


@pytest.mark.parametrize("action", ["cancel", "selection", "failure"])
def test_batch_background_cancellation_failure_and_settings_invalidation(
    workspace, source, qtbot, monkeypatch, action  # noqa: F811
):
    from cervical_imu_lab.ui import analysis_preview_job

    workspace.register_result(source, select=True)
    assert workspace.refresh_scientific_preview()
    previous = dict(workspace._prepared_previews)
    entered, release = Event(), Event()
    threads, ticks = [], []

    def delayed(*args):
        threads.append(get_ident())
        entered.set()
        assert release.wait(10)
        if action == "failure":
            raise RuntimeError("test failure")
        return {}, {}, 0.1

    monkeypatch.setattr(analysis_preview_job, "prepare_all_previews", delayed)
    timer = QTimer(workspace)
    timer.timeout.connect(lambda: ticks.append(1))
    timer.start(10)
    try:
        assert workspace.generate_all_figures()
        qtbot.waitUntil(entered.is_set)
        qtbot.waitUntil(lambda: len(ticks) >= 3)
        assert threads[0] != get_ident()
        if action == "cancel":
            workspace.cancel_scientific_preview()
        elif action == "selection":
            workspace.set_selection(tuple(source.trial_series)[:2])
        release.set()
        qtbot.waitUntil(lambda: workspace._preview_future is None, timeout=10000)
        assert workspace._prepared_previews == previous
        assert workspace.figure_message.text().startswith("Failed" if action == "failure" else "Cancelled")
        assert workspace.generate_all_button.isEnabled()
    finally:
        release.set()
        timer.stop()
        workspace.shutdown()


def test_mutation_during_batch_is_rejected(source, monkeypatch):  # noqa: F811
    analysis = make_analysis_specification(source)
    service = publication.ScientificFigureService()
    render = service.render

    def mutate(*args):
        figure = render(*args)
        source.positions[0, 0, 0] += 1
        return figure

    monkeypatch.setattr(service, "render", mutate)
    with pytest.raises(ValueError, match="changed source"):
        prepare_all_previews(service, source, [(analysis, "external_angle_overlay_total")],
                             Event(), PreviewCache(), Queue(), {})


def test_changed_settings_do_not_automatically_reuse_old_figure(workspace, source, qtbot):  # noqa: F811
    workspace.register_result(source, select=True)
    assert workspace.refresh_scientific_preview()
    previous = dict(workspace._prepared_previews)
    workspace.set_selection(tuple(source.trial_series)[:2])
    qtbot.wait(20)
    assert workspace._canvas is None
    assert workspace._cached_figure(workspace.current_specification()) is None
    assert workspace._prepared_previews == previous


def test_pregenerated_cache_is_bounded(workspace):  # noqa: F811
    limit = 2 * sum(map(len, FIGURE_HOMES.values()))
    for index in range(limit + 3):
        workspace._remember_prepared((str(index), "fixture"), (object(), object()))
    assert len(workspace._prepared_previews) == limit
    assert ("0", "fixture") not in workspace._prepared_previews
