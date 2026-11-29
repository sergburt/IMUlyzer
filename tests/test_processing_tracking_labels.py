from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QComboBox, QLabel

from cervical_imu_lab.ui.processing_tracking_results import ProcessingTrackingResults


@pytest.mark.parametrize(
    "mode, label", [("forward_only", "Forward-only"), ("forward_backward", "Forward/backward")]
)
@pytest.mark.parametrize("compatible", [True, False])
def test_compact_revision_label_preserves_identity_and_details(qtbot, mode, label, compatible):
    combo, note = QComboBox(), QLabel()
    qtbot.addWidget(combo)
    qtbot.addWidget(note)
    row = {
        "mode": mode,
        "backend": "tapnext",
        "revision_id": "0259c5da-full-revision",
        "dataset_sha256": "exact-dataset",
        "descriptor_sha256": "descriptor",
        "video_identity": {"sha256": "video"},
        "created_utc": "2026-09-18T08:14:29+00:00",
        "start_s": 7.06667,
        "end_s": 122.107,
        "unavailable_reason": "" if compatible else "Missing source",
    }
    state = SimpleNamespace(
        controls=SimpleNamespace(tracking_results=combo, tracking_note=note),
        active_video=lambda: "video",
        selections={"video": "exact-dataset"},
        identities={"source": {"sha256": "video", "timeline": "timeline"}},
        rows={"exact-dataset": row},
        loaded={"exact-dataset": object()},
        error="",
        _pending={},
        _compatible=lambda *_: compatible,
    )
    ProcessingTrackingResults._render(state)
    expected = f"TAPNext++ · {label} · 2026-09-18 08:14:29 UTC"
    assert combo.currentText() == expected + ("" if compatible else " · Unavailable")
    assert combo.currentData() == "exact-dataset"
    assert note.isHidden() and not note.text()
    item = combo.model().item(0)
    assert item.isEnabled() == compatible
    for detail in ("tapnext", row["revision_id"], "exact-dataset", "7.06667–122.107 s"):
        assert detail in item.toolTip()
