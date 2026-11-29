from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QDialogButtonBox

from cervical_imu_lab.ui.cad_sensor_centre import (
    CadSensorCentreDialog,
    load_landmark,
    save_landmark,
    validate_landmark,
)


def mesh():
    return SimpleNamespace(
        vertices_mm=np.array([[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [4.0, 12.0, 6.0], [0.0, 12.0, 6.0]]),
        faces=np.array([[0, 1, 2], [0, 2, 3]]),
    )


def test_two_projection_clicks_require_explicit_third_coordinate_and_review(qtbot):
    dialog = CadSensorCentreDialog(mesh())
    qtbot.addWidget(dialog)
    dialog.show()
    qtbot.waitExposed(dialog)
    save = dialog.buttons.button(QDialogButtonBox.StandardButton.Save)
    assert dialog.point() is None and not save.isEnabled()
    point = dialog.picker.screen_points()[2]
    qtbot.mouseClick(dialog.picker, Qt.MouseButton.LeftButton, pos=QPoint(*np.rint(point).astype(int)))
    assert dialog.point() is None  # XY cannot invent Z.
    dialog.reviewed.setChecked(True)
    assert not save.isEnabled()
    dialog.plane.setCurrentText("YZ")
    point = dialog.picker.screen_points()[2]
    qtbot.mouseClick(dialog.picker, Qt.MouseButton.LeftButton, pos=QPoint(*np.rint(point).astype(int)))
    np.testing.assert_allclose(dialog.point(), [4, 12, 6], atol=0.1)
    assert not dialog.reviewed.isChecked() and not save.isEnabled()
    dialog.reviewed.setChecked(True)
    assert save.isEnabled()
    dialog.coordinates[0].setValue(0)
    assert not save.isEnabled()
    dialog.reviewed.setChecked(True)
    save.click()
    assert dialog.result() == dialog.DialogCode.Accepted


def test_existing_centre_needs_review_and_cancel_does_not_accept(qtbot):
    dialog = CadSensorCentreDialog(mesh(), [0, -2, 3], plane="XZ")
    qtbot.addWidget(dialog)
    np.testing.assert_array_equal(dialog.point(), [0, -2, 3])
    dialog.accept()
    assert dialog.result() == dialog.DialogCode.Rejected
    dialog.buttons.button(QDialogButtonBox.StandardButton.Cancel).click()
    assert dialog.result() == dialog.DialogCode.Rejected


def test_zoomed_centre_picker_uses_same_inverse_projection(qtbot):
    dialog = CadSensorCentreDialog(mesh(), [0, 0, 3])
    qtbot.addWidget(dialog)
    dialog.show()
    point = dialog.picker.screen_points()[2].copy()
    dialog.picker.zoom_by(4, point)
    qtbot.mouseClick(dialog.picker, Qt.MouseButton.LeftButton, pos=QPoint(*np.rint(point).astype(int)))
    np.testing.assert_allclose(dialog.point(), [4, 12, 3], atol=0.03)


def test_landmark_saved_by_exact_cad_identity_and_old_record_unchanged(tmp_path):
    first = save_landmark(tmp_path, "a" * 64, [1, 2, 3])
    assert load_landmark(tmp_path, "a" * 64) == first
    assert load_landmark(tmp_path, "b" * 64) is None
    second = save_landmark(tmp_path, "a" * 64, [4, 5, 6])
    assert load_landmark(tmp_path, "a" * 64) == second
    assert first["point_mm"] == [1, 2, 3]
    with pytest.raises(ValueError, match="does not match"):
        validate_landmark(first, "b" * 64)
    with pytest.raises(ValueError, match="integrity"):
        validate_landmark({**first, "point_mm": [7, 8, 9]}, "a" * 64)
    with pytest.raises(ValueError):
        validate_landmark([], "a" * 64)


@pytest.mark.parametrize("point", [[float("nan"), 2, 3], [1, 2], [1, float("inf"), 3]])
def test_invalid_points_cannot_be_saved(tmp_path, point):
    with pytest.raises(ValueError):
        save_landmark(tmp_path, "a" * 64, point)
    assert not (tmp_path / "CAD Landmarks").exists()
