"""UI responsiveness, exact legacy hashes, scoped caching and list preferences."""

import json
from collections.abc import Mapping
from concurrent.futures import CancelledError
from dataclasses import fields, is_dataclass, replace
from enum import StrEnum
from pathlib import Path
from threading import Event, get_ident

import numpy as np
import pytest
from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtWidgets import QListWidget
from test_analysis_workspace import source, workspace  # noqa: F401

from cervical_imu_lab.services import scientific_figures as publication
from cervical_imu_lab.services import scientific_identity as identity
from cervical_imu_lab.services.analysis_selection import make_analysis_specification, result_semantic_sha256
from cervical_imu_lab.services.estimator_branches import pack_estimator_branches
from cervical_imu_lab.services.preview_snapshot import scoped_json_sha256, verified_preview_snapshot
from cervical_imu_lab.ui.analysis_preview_job import prepare_preview


def legacy_json_value(value):
    """Pre-optimization canonical conversion; permanent compatibility oracle."""
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: legacy_json_value(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, np.ndarray):
        return legacy_json_value(value.tolist())
    if isinstance(value, np.generic):
        return legacy_json_value(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return {"nonfinite": "nan" if np.isnan(value) else ("+inf" if value > 0 else "-inf")}
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, StrEnum):
        return value.value
    if isinstance(value, Mapping):
        return {str(key): legacy_json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [legacy_json_value(item) for item in value]
    return value


def test_canonical_bytes_preserved_for_arrays_nonfinite_and_nested_metadata(source):  # noqa: F811
    payload = {
        "run": {key: getattr(source, key) for key in ("positions", "arrays", "diagnostics", "context")},
        "selection": make_analysis_specification(source),
        "special": np.array([np.nan, np.inf, -np.inf, -0.0, 1e-8]),
        "float32": np.linspace(-3, 3, 50, dtype=np.float32).reshape(5, 10),
        "integers": np.array([2**63 + 1], dtype=np.uint64),
        "unicode": "τ · λ",
        "scalar": np.array(3.0),
        "empty": np.empty((0, 2)),
        "path": Path("source"),
    }

    def encode(value):
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)

    assert encode(publication._json_value(payload)) == encode(legacy_json_value(payload))
    expected = publication._canonical_sha256(payload)
    with verified_preview_snapshot(source, Event()):
        assert publication._canonical_sha256(payload) == expected


def test_preview_snapshot_cache_does_not_hide_mutations_outside_job(source, monkeypatch):  # noqa: F811
    calls = []
    uncached = identity._uncached_result_sha256
    monkeypatch.setattr(
        identity, "_uncached_result_sha256", lambda result: (calls.append(id(result)), uncached(result))[1]
    )
    original = result_semantic_sha256(source)
    with verified_preview_snapshot(source, Event()) as frozen:
        assert result_semantic_sha256(frozen) == original
        assert result_semantic_sha256(frozen) == original
        with pytest.raises(ValueError):
            frozen.positions.setflags(write=True)
        with pytest.raises(TypeError):
            frozen.parameters["unexpected"] = 3
        source.positions[0, 0, 0] += 1
        assert result_semantic_sha256(frozen) == original
    assert result_semantic_sha256(source) != original
    assert len(calls) == 3  # Original, one private snapshot, changed original.


def test_incremental_hash_obeys_cancellation_between_batches(source, monkeypatch):  # noqa: F811
    cancel = Event()
    chunks = []

    def changing_stream(*_args, **_kwargs):
        for index in range(10000):
            chunks.append(index)
            if index == 100:
                cancel.set()
            yield "0"

    monkeypatch.setattr(json.JSONEncoder, "iterencode", changing_stream)
    with verified_preview_snapshot(source, cancel), pytest.raises(CancelledError):
        scoped_json_sha256({})
    assert len(chunks) == 4096


def test_multibranch_preview_hashes_each_exact_source_only_once(source, monkeypatch):  # noqa: F811
    run = pack_estimator_branches(
        "causal_vqf", {"causal_vqf": source, "offline_vqf": replace(source, algorithm_name="OfflineVQF")}
    )
    analysis = make_analysis_specification(run, estimator_branch_ids=("causal_vqf", "offline_vqf"))
    calls = []
    uncached = identity._uncached_result_sha256
    monkeypatch.setattr(
        identity, "_uncached_result_sha256", lambda result: (calls.append(result), uncached(result))[1]
    )
    figure, _ = prepare_preview(
        publication.ScientificFigureService(), run, analysis, "external_angle_overlay_total", Event()
    )
    assert len(calls) == 3  # Whole RUN plus two branch identities, not per validation/render pass.
    assert len(figure.axes[0].lines) > 0
    figure.clear()


@pytest.mark.parametrize("invalidate", [False, True])
def test_async_preview_keeps_ui_alive_and_discards_stale_result(
    workspace, source, qtbot, monkeypatch, invalidate  # noqa: F811
):  # noqa: F811
    workspace.register_result(source, select=True)
    started, release = Event(), Event()
    real_render = workspace.service.render
    threads = []

    def delayed(*args, **kwargs):
        threads.append(get_ident())
        started.set()
        assert release.wait(5)
        return real_render(*args, **kwargs)

    monkeypatch.setattr(workspace.service, "render", delayed)
    ticks = []
    timer = QTimer(workspace)
    timer.timeout.connect(lambda: ticks.append(1))
    timer.start(10)
    try:
        workspace.preview_button.click()
        qtbot.waitUntil(started.is_set)
        assert threads[0] != get_ident()
        qtbot.waitUntil(lambda: len(ticks) >= 5)
        assert workspace.cancel_preview_button.isVisibleTo(workspace)
        if invalidate:
            workspace.open_view("repeatability")
        release.set()
        qtbot.waitUntil(lambda: workspace._preview_future is None, timeout=10000)
        assert (workspace._canvas is None) == invalidate
        assert workspace.export_selected_button.isEnabled() != invalidate
    finally:
        release.set()
        qtbot.waitUntil(lambda: workspace._preview_future is None, timeout=10000)
        timer.stop()


def test_cancel_and_changed_source_are_fail_closed(workspace, source, qtbot, monkeypatch):  # noqa: F811
    workspace.register_result(source, select=True)
    workspace.start_scientific_preview()
    workspace.cancel_scientific_preview()
    qtbot.waitUntil(lambda: workspace._preview_future is None, timeout=10000)
    assert workspace._canvas is None and not workspace.export_selected_button.isEnabled()
    source.positions[0, 0, 0] += 1  # Same ID, changed content must still be rejected.
    workspace.start_scientific_preview()
    qtbot.waitUntil(lambda: workspace._preview_future is None, timeout=10000)
    assert "source changed" in workspace.figure_message.text()
    assert workspace._canvas is None


def test_open_list_defaults_to_causal_and_remembers_only_multi_selection(workspace, source, tmp_path):  # noqa: F811
    workspace._settings = QSettings(str(tmp_path / "preferences.ini"), QSettings.Format.IniFormat)
    run = pack_estimator_branches("offline_vqf", {"causal_vqf": source, "offline_vqf": source})
    workspace.register_result(run, select=True)
    selector = workspace.estimator_selector
    assert isinstance(selector, QListWidget)
    assert selector.checked_data() == ("causal_vqf",)
    selector.set_all_checked(True)
    key = "appearance/analysis_estimator_branches"
    assert workspace._settings.value(key) == ["causal_vqf", "offline_vqf"]
    workspace._populate_estimators()
    assert selector.checked_data() == ("causal_vqf", "offline_vqf")
    selector.item(1).setCheckState(Qt.CheckState.Unchecked)
    assert not workspace._settings.contains(key)
    workspace._populate_estimators()
    assert selector.checked_data() == ("causal_vqf",)
    # Session-specific evidence restores exactly, even a nondefault single branch.
    workspace._populate_estimators(("offline_vqf",))
    assert selector.checked_data() == ("offline_vqf",)


def test_shutdown_restores_controls_if_window_remains_open(workspace, source, qtbot):  # noqa: F811
    workspace.register_result(source, select=True)
    workspace.start_scientific_preview()
    assert not workspace.preview_button.isEnabled()
    workspace._preview_cancel.set()
    qtbot.waitUntil(workspace._preview_future.done, timeout=10000)
    assert workspace.shutdown()
    assert workspace.preview_button.isEnabled()
    assert not workspace.cancel_preview_button.isVisibleTo(workspace)
    assert workspace._preview_future is None
    assert workspace.start_scientific_preview()
    qtbot.waitUntil(lambda: workspace._preview_future is None, timeout=10000)
    assert workspace._canvas is not None
