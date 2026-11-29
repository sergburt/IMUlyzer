"""Model-window configuration is independent, persistent and backend-scoped."""

from __future__ import annotations

import hashlib
import json
import os
from copy import deepcopy
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from test_video_workbench import _configure_profile, _map_edges, _synthetic_video

from cervical_imu_lab.services import DemoWorkbenchAdapter
from cervical_imu_lab.ui.video_workbench import (
    _BACKEND_FALLBACK,
    VideoTrackingWorkbench,
    _paired_branch_label,
    _paired_factor_classification,
    _PairedABResult,
    _resolve_saved_backend_identity,
)
from cervical_imu_lab.video.preprocessing import PreprocessingConfig, PreprocessingProfile


def test_default_configuration_hash_is_backward_compatible():
    config = PreprocessingConfig()
    legacy_payload = config.canonical_payload()
    assert "model_input_resolution" not in legacy_payload
    expected = hashlib.sha256(
        json.dumps(legacy_payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    assert config.configuration_sha256 == expected
    assert PreprocessingConfig.from_canonical_payload(legacy_payload) == config


@pytest.mark.parametrize("resolution", [256, 512])
def test_explicit_resolution_is_hashed_and_roundtrips(resolution):
    config = PreprocessingConfig.preset("off_original", model_input_resolution=resolution)
    assert config.output_size_wh is None
    assert config.canonical_payload()["model_input_resolution"] == resolution
    assert config.configuration_sha256 != PreprocessingConfig().configuration_sha256
    assert (
        PreprocessingConfig.from_canonical_payload(json.loads(json.dumps(config.canonical_payload())))
        == config
    )
    for backend in ("tapir", "bootstapir", "tapir_online", "bootstapir_online", "tapnext"):
        config.validate_backend(backend)
    for backend in ("klt", "advanced_klt", "cotracker3", "spatialtrackerv2"):
        with pytest.raises(ValueError, match="Runtime default"):
            config.validate_backend(backend)


@pytest.mark.parametrize("resolution", [0, 128, 384, 513, True, 512.0, "512"])
def test_unsupported_resolution_is_rejected(resolution):
    with pytest.raises(ValueError, match="model input resolution"):
        PreprocessingConfig(model_input_resolution=resolution)


@pytest.mark.parametrize("backend", ["bootstapir", "bootstapir_online", "tapir_online"])
def test_separated_learned_backends_keep_rgb_contract(backend):
    config = PreprocessingConfig.preset(PreprocessingProfile.CLASSICAL_GRAY)
    with pytest.raises(ValueError, match="official RGB"):
        config.validate_backend(backend)


@pytest.fixture
def resolution_tab(qtbot, tmp_path):
    folder = tmp_path / "measurments" / "video"
    folder.mkdir(parents=True)
    edges = _synthetic_video(folder / "E1.mp4", frames=5)
    tab = VideoTrackingWorkbench(tmp_path, DemoWorkbenchAdapter())
    qtbot.addWidget(tab)
    _configure_profile(tab)
    _map_edges(tab, edges)
    tab.backend_combo.addItem("TAPIR Offline test runtime", {"id": "tapir", "available": True})
    tab.backend_combo.setCurrentIndex(tab.backend_combo.count() - 1)
    return tab


def test_fallback_dropdown_separates_models_and_temporal_modes():
    names = {entry[0]: entry[1] for entry in _BACKEND_FALLBACK}
    assert names["tapnext"] == "TAPNext++"
    assert names["tapir"] == "TAPIR Offline"
    assert names["bootstapir"] == "BootsTAPIR Offline"
    assert names["tapir_online"] == "TAPIR Online / causal"
    assert names["bootstapir_online"] == "BootsTAPIR Online / causal"


def test_normal_and_ab_resolution_are_independent_and_persist(resolution_tab, tmp_path):
    tab = resolution_tab
    tab.model_input_resolution_combo.setCurrentIndex(2)
    tab.ab_model_input_resolution_a_combo.setCurrentIndex(0)
    tab.ab_model_input_resolution_b_combo.setCurrentIndex(1)
    tab.ab_profile_b_combo.setCurrentIndex(tab.ab_profile_b_combo.findData("off"))
    assert tab._preprocessing_config().model_input_resolution == 512
    assert tab._preprocessing_config(model_input_resolution=None).model_input_resolution is None
    payload = tab.session_payload()["preprocessing"]
    assert payload["model_input_resolution"] == 512
    assert payload["ab_model_input_resolution_a"] is None
    assert payload["ab_model_input_resolution_b"] == 256
    saved = tab.save_session(tmp_path / "resolution-session.json")
    tab.model_input_resolution_combo.setCurrentIndex(0)
    tab.ab_model_input_resolution_a_combo.setCurrentIndex(2)
    tab.ab_model_input_resolution_b_combo.setCurrentIndex(0)
    tab.load_session(saved)
    assert tab.model_input_resolution_combo.currentData() == 512
    assert tab.ab_model_input_resolution_a_combo.currentData() is None
    assert tab.ab_model_input_resolution_b_combo.currentData() == 256
    assert tab.ab_profile_b_combo.currentData() == "off"


def test_same_profile_different_resolution_reaches_paired_worker(resolution_tab):
    tab = resolution_tab
    tab.model_input_resolution_combo.setCurrentIndex(2)
    tab.ab_profile_b_combo.setCurrentIndex(tab.ab_profile_b_combo.findData("off"))
    tab.ab_model_input_resolution_b_combo.setCurrentIndex(2)
    captured = []
    tab._pool = SimpleNamespace(start=captured.append)
    try:
        assert tab._start_ab_worker()
        worker = captured[0]
        assert worker.worker_a.preprocessing_config.model_input_resolution is None
        assert worker.worker_b.preprocessing_config.model_input_resolution == 512
        assert (
            worker.descriptor["configuration_a"]["profile"] == worker.descriptor["configuration_b"]["profile"]
        )
        assert worker.descriptor["configuration_sha256_a"] != worker.descriptor["configuration_sha256_b"]
        assert worker.descriptor["configuration_b"]["model_input_resolution"] == 512
        assert not tab.model_input_resolution_combo.isEnabled()
        assert not tab.ab_model_input_resolution_b_combo.isEnabled()
    finally:
        tab._active_worker = None


def test_normal_worker_captures_resolution(resolution_tab):
    tab = resolution_tab
    tab.model_input_resolution_combo.setCurrentIndex(2)
    captured = []
    tab._pool = SimpleNamespace(start=captured.append)
    try:
        assert tab.start_tracking()
        assert captured[0].preprocessing_config.model_input_resolution == 512
    finally:
        tab._active_worker = None


def test_tapnext_ab_records_resolution_and_checkpoint_confounding(resolution_tab):
    tab = resolution_tab
    tab.backend_combo.addItem("TAPNext++ test runtime", {"id": "tapnext", "available": True})
    tab.backend_combo.setCurrentIndex(tab.backend_combo.count() - 1)
    tab.ab_profile_b_combo.setCurrentIndex(tab.ab_profile_b_combo.findData("off"))
    tab.ab_model_input_resolution_a_combo.setCurrentIndex(1)
    tab.ab_model_input_resolution_b_combo.setCurrentIndex(2)
    captured = []
    tab._pool = SimpleNamespace(start=captured.append)
    try:
        assert tab._start_ab_worker()
        assert captured[0].descriptor["model_checkpoint_factor_differs"] is True
        assert "checkpoint" in tab.ab_status.text()
    finally:
        tab._active_worker = None


def test_resolution_labels_distinguish_identical_preprocessing_profiles():
    pair = _PairedABResult(
        None,
        None,
        "off_original",
        "off_original",
        {},
        "a" * 64,
        {"configuration_a": {}, "configuration_b": {"model_input_resolution": 512}},
    )
    assert "runtime default" in _paired_branch_label(pair, "a")
    assert "512 × 512" in _paired_branch_label(pair, "b")


def test_actual_model_window_controls_render(qtbot, tmp_path):
    from PySide6.QtGui import QFont, QFontDatabase
    from PySide6.QtWidgets import QApplication, QGroupBox, QVBoxLayout, QWidget

    font_id = QFontDatabase.addApplicationFont("C:/Windows/Fonts/segoeui.ttf")
    families = QFontDatabase.applicationFontFamilies(font_id)
    assert families, "The offscreen screenshot requires an explicit readable font"
    QApplication.setFont(QFont(families[0], 9))

    tab = VideoTrackingWorkbench(tmp_path, DemoWorkbenchAdapter())
    qtbot.addWidget(tab)
    group = next(widget for widget in tab.findChildren(QGroupBox)
                 if widget.title() == "Tracking input")
    view = QWidget()
    qtbot.addWidget(view)
    layout = QVBoxLayout(view)
    layout.addWidget(tab.backend_combo)
    layout.addWidget(group)
    layout.addWidget(tab.ab_comparison_group)
    tapir_index = next(
        index
        for index in range(tab.backend_combo.count())
        if tab.backend_combo.itemData(index)["id"] == "tapir"
    )
    tab.backend_combo.setCurrentIndex(tapir_index)
    tab.model_input_resolution_combo.setCurrentIndex(2)
    tab.ab_profile_b_combo.setCurrentIndex(tab.ab_profile_b_combo.findData("off"))
    tab.ab_model_input_resolution_a_combo.setCurrentIndex(1)
    tab.ab_model_input_resolution_b_combo.setCurrentIndex(2)
    view.resize(900, 1120)
    view.show()
    QApplication.processEvents()
    assert tab.model_input_resolution_combo.isVisible()
    assert tab.ab_model_input_resolution_a_combo.isVisible()
    assert tab.ab_model_input_resolution_b_combo.isVisible()
    destination = tmp_path / "tracker-resolution-controls.png"
    assert view.grab().save(str(destination))
    print(f"MODEL_WINDOW_SCREENSHOT={destination}")


@pytest.mark.parametrize("variant,expected", [("bootstapir", "bootstapir"), ("tapir", "tapir")])
def test_legacy_runtime_identity_overrides_old_combined_label_without_mutation(variant, expected):
    payload = {"tracking_backend": "tapir", "tracking_backend_display_name": "TAPIR / BootsTAPIR"}
    envelope = {
        "tracking_result": {"backend_id": "tapir", "metadata": {"runtime": {"model_variant": variant}}}
    }
    before = deepcopy((payload, envelope))
    backend, note, status = _resolve_saved_backend_identity(payload, envelope)
    assert backend == expected
    assert status != "ambiguous_legacy"
    assert note
    assert (payload, envelope) == before


def test_legacy_combined_label_missing_or_conflicting_evidence_warns():
    payload = {"tracking_backend": "tapir", "tracking_backend_display_name": "TAPIR / BootsTAPIR"}
    assert _resolve_saved_backend_identity(payload)[2] == "ambiguous_legacy"
    payload.pop("tracking_backend_display_name")
    assert _resolve_saved_backend_identity(payload)[2] == "ambiguous_legacy"
    payload["tracking_backend_runtime"] = {"model_variant": "tapir"}
    envelope = {"tracking_summary": {"runtime": {"model_variant": "bootstapir"}}}
    assert _resolve_saved_backend_identity(payload, envelope)[2] == "ambiguous_legacy"


def test_legacy_paired_combined_label_remains_ambiguous_without_rewriting_descriptor():
    descriptor = {"backend": {"id": "tapir", "display_name": "TAPIR / BootsTAPIR"}, "run_id": "a" * 64}
    payload = {"tracking_backend": "tapir", "paired_ab": {"a" * 64: {"descriptor": descriptor}}}
    before = deepcopy(payload)
    assert _resolve_saved_backend_identity(payload)[2] == "ambiguous_legacy"
    assert payload == before


@pytest.mark.parametrize(
    "variant,expected", [("bootstapir", "bootstapir"), ("tapir", "tapir"), (None, "tapir")]
)
def test_legacy_session_selection_migration_or_warning_persists(
    resolution_tab, tmp_path, monkeypatch, variant, expected
):
    from cervical_imu_lab.video import persistence

    tab = resolution_tab
    destination = tab.save_session(tmp_path / "legacy-selection.json")
    saved = persistence.load_annotation_session(destination)
    saved["ui_state"].pop("tracking_backend_identity")
    if variant is not None:
        saved["tracking_summary"] = {"backend_id": "tapir", "runtime": {"model_variant": variant}}
    original = deepcopy(saved)
    monkeypatch.setattr(persistence, "load_annotation_session", lambda _path: saved)
    tab.load_session(destination)
    assert tab.backend_combo.currentData()["id"] == expected
    assert saved == original
    identity = tab.session_payload()["tracking_backend_identity"]
    assert identity["schema"] == "separate_tracker_choices.v1"
    assert identity["compatibility_note"] in tab.backend_note.text()
    if variant is None:
        assert identity["resolution"] == "ambiguous_legacy"
        assert "exact algorithm replay is unverified" in tab.tracking_status.text()
        assert _resolve_saved_backend_identity(tab.session_payload())[2] == "ambiguous_legacy"
        tab.backend_combo.activated.emit(tab.backend_combo.currentIndex())
        assert tab.session_payload()["tracking_backend_identity"]["resolution"] == "explicit_selection"
        assert "explicitly selected" in tab.tracking_status.text()
    else:
        assert identity["resolution"] != "ambiguous_legacy"


@pytest.mark.parametrize(
    "change_profile,change_checkpoint,expected_factors",
    [
        (False, False, ["model_input_resolution"]),
        (True, False, ["input_preprocessing", "model_input_resolution"]),
        (False, True, ["model_input_resolution", "model_checkpoint"]),
    ],
)
def test_model_resolution_factor_is_not_conflated_with_preprocessing_or_checkpoint(
    change_profile, change_checkpoint, expected_factors
):
    descriptor = {
        "configuration_a": {"profile": "off_original", "model_input_resolution": 256},
        "configuration_b": {
            "profile": "learned_rgb_identity" if change_profile else "off_original",
            "model_input_resolution": 512,
        },
        "configuration_sha256_a": "a" * 64,
        "configuration_sha256_b": "b" * 64,
        "geometry_configuration_sha256_a": "c" * 64,
        "geometry_configuration_sha256_b": "c" * 64,
        "model_checkpoint_factor_differs": change_checkpoint,
    }
    before = deepcopy(descriptor)
    metrics = _paired_factor_classification(descriptor)
    assert metrics["changed_factor_names"] == expected_factors
    assert metrics["one_factor_at_a_time"] is (len(expected_factors) == 1)
    assert metrics["comparison_confounded_by_multiple_changed_factors"] is (len(expected_factors) > 1)
    assert descriptor == before
