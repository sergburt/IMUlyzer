"""Distinct original/Boots TAPNext UI identities never inherit ++ capabilities."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from test_video_ab_review import _result
from test_video_tracker_resolution_ui import resolution_tab  # noqa: F401

from cervical_imu_lab.ui.video_observation_status import NEURAL_BACKENDS, observation_display
from cervical_imu_lab.ui.video_workbench import (
    _BACKEND_FALLBACK,
    _REVIEWED_KEYFRAME_BACKEND_IDS,
    VideoTrackingWorkbench,
    _resolve_saved_backend_identity,
)
from cervical_imu_lab.video.persistence import export_tracking_results
from cervical_imu_lab.video.preprocessing import PreprocessingConfig

VARIANTS = {
    "tapnext_base": "TAPNext Online / causal",
    "bootstapnext": "BootsTAPNext Online / causal",
}


@pytest.mark.parametrize("backend", VARIANTS)
@pytest.mark.parametrize("resolution", [None, 256, 512])
def test_original_and_boots_tapnext_have_explicit_native256_contract(backend, resolution):
    config = PreprocessingConfig(model_input_resolution=resolution)
    if resolution == 512:
        with pytest.raises(ValueError, match="no supported 512 checkpoint"):
            config.validate_backend(backend)
    else:
        config.validate_backend(backend)


@pytest.mark.parametrize("backend", VARIANTS)
def test_variants_keep_learned_rgb_and_prediction_provenance(backend):
    with pytest.raises(ValueError, match="official RGB"):
        PreprocessingConfig.preset("classical_gray").validate_backend(backend)
    assert backend in NEURAL_BACKENDS
    display = observation_display(f"{backend}_model_visible_prediction", [False, False])
    assert display.model_prediction
    assert not display.partial
    assert "not" in display.detail.lower()


def test_fallback_variant_names_and_plusplus_identity_are_separate():
    names = {item[0]: item[1] for item in _BACKEND_FALLBACK}
    for backend, label in VARIANTS.items():
        assert names[backend] == label
        assert backend not in _REVIEWED_KEYFRAME_BACKEND_IDS
        assert _resolve_saved_backend_identity({"tracking_backend": backend})[0] == backend
    assert names["tapir"] == "TAPIR Offline"
    assert names["tapnext"] == "TAPNext++"
    assert "tapnext" in _REVIEWED_KEYFRAME_BACKEND_IDS
    assert _resolve_saved_backend_identity({"tracking_backend": "tapnext"})[0] == "tapnext"


@pytest.mark.parametrize("backend", VARIANTS)
def test_variant_ui_disables512_and_corrections_and_roundtrips_identity(request, tmp_path, backend):
    tab = request.getfixturevalue("resolution_tab")
    tab.backend_combo.addItem(VARIANTS[backend], {"id": backend, "available": True})
    tab.backend_combo.setCurrentIndex(tab.backend_combo.count() - 1)
    for combo in (
        tab.model_input_resolution_combo,
        tab.ab_model_input_resolution_a_combo,
        tab.ab_model_input_resolution_b_combo,
    ):
        assert combo.model().item(combo.findData(256)).isEnabled()
        option512 = combo.model().item(combo.findData(512))
        assert not option512.isEnabled()
        assert "512 checkpoint" in option512.toolTip()
    assert not tab._reviewed_keyframes_selected()
    assert not tab.add_keyframe_button.isEnabled()
    assert "exclusive to TAPNext++" in tab.backend_note.text()
    tab.model_input_resolution_combo.setCurrentIndex(tab.model_input_resolution_combo.findData(256))
    destination = tab.save_session(tmp_path / f"{backend}-session.json")
    tab.backend_combo.setCurrentIndex(0)
    tab.load_session(destination)
    assert tab.backend_combo.currentData()["id"] == backend
    assert tab.model_input_resolution_combo.currentData() == 256
    assert tab.session_payload()["tracking_backend_identity"]["backend_id"] == backend
    tab._tracking_result = SimpleNamespace(backend_id=backend, metadata={"tapnext_baseline_result": True})
    assert not tab._tapnext_has_corrections()
    tab._tracking_result = None


@pytest.mark.parametrize("backend", VARIANTS)
def test_variant_exports_retain_learned_evidence_and_exact_backend_id(tmp_path, backend):
    result = _result(backend)
    exported = export_tracking_results(tmp_path / backend, result)
    provenance = json.loads(exported["provenance"].read_text(encoding="utf-8"))
    assert provenance["backend_id"] == backend
    assert provenance["evidence"]["learned_coordinates_are_model_predictions_not_direct_observations"]
    assert not provenance["evidence"]["support_only_pose_requires_explicit_rigid_patch_inference"]
    assert not any("tapnext_correction" in name for name in exported)


def test_exact_algorithm_dropdown_and_native_window_controls_render(qtbot, tmp_path):
    from PySide6.QtGui import QFont, QFontDatabase
    from PySide6.QtWidgets import QApplication, QGroupBox, QVBoxLayout, QWidget

    from cervical_imu_lab.services import DemoWorkbenchAdapter

    font_id = QFontDatabase.addApplicationFont("C:/Windows/Fonts/segoeui.ttf")
    families = QFontDatabase.applicationFontFamilies(font_id)
    assert families
    QApplication.setFont(QFont(families[0], 9))
    tab = VideoTrackingWorkbench(tmp_path, DemoWorkbenchAdapter())
    qtbot.addWidget(tab)
    group = next(widget for widget in tab.findChildren(QGroupBox)
                 if widget.title() == "Tracking input")
    panel = QWidget()
    qtbot.addWidget(panel)
    layout = QVBoxLayout(panel)
    layout.addWidget(tab.backend_combo)
    layout.addWidget(group)
    layout.addWidget(tab.ab_comparison_group)
    index = next(
        index
        for index in range(tab.backend_combo.count())
        if tab.backend_combo.itemData(index)["id"] == "bootstapnext"
    )
    tab.backend_combo.setCurrentIndex(index)
    tab.model_input_resolution_combo.setCurrentIndex(tab.model_input_resolution_combo.findData(256))
    panel.resize(900, 1120)
    panel.show()
    QApplication.processEvents()
    controls_path = tmp_path / "bootstapnext-native-window-controls.png"
    assert panel.grab().save(str(controls_path))
    tab.backend_combo.showPopup()
    QApplication.processEvents()
    menu_path = tmp_path / "separate-tapnext-algorithm-menu.png"
    assert tab.backend_combo.view().window().grab().save(str(menu_path))
    tab.backend_combo.hidePopup()
    print(f"VARIANT_CONTROLS_SCREENSHOT={controls_path}")
    print(f"VARIANT_MENU_SCREENSHOT={menu_path}")
