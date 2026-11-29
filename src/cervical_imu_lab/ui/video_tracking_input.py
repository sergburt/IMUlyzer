"""One input-permission rule for current and paired tracking configurations."""

from cervical_imu_lab.video.tracking_execution import CLASSICAL_BACKENDS, execution_plan


def plan(tab):
    backend = str((tab.backend_combo.currentData() or {}).get("id", "klt"))
    anchors = tab._reviewed_tracking_keyframes()
    start = tab.start_frame_spin.value()
    if hasattr(tab, "shared_video_registry") and tab._annotation_frame_index is not None:
        start = tab._annotation_frame_index
    declared = {(int(frame), sensor) for frame, entries in tab._corrections.items()
                if start < int(frame) <= tab.stop_frame_spin.value()
                for sensor, entry in entries.items() if entry.get("reviewed_keyframe")}
    consumed = {(frame, edge.sensor_id) for frame, edges in anchors.items() for edge in edges}
    unsupported = sorted(declared - consumed)
    result = execution_plan(backend, {frame for frame, _sensor in declared} | set(anchors),
                            tapnext_correction_mode=tab.correction_mode_combo.currentData())
    if unsupported:
        reason = ("Reviewed corrections lack supported visible position anchors: "
                  + ", ".join(f"frame {frame}/{sensor}" for frame, sensor in unsupported)
                  + ". Occluded, incomplete or unverified entries cannot drive retracking; "
                  "review these annotations. Saved evidence is retained.")
        result.update(blocked_reason=reason, label=reason, reviewed_frames_used=())
    return result


def refresh(tab):
    if not hasattr(tab, "backend_combo") or not hasattr(tab, "input_permission_note"):
        return
    backend = str((tab.backend_combo.currentData() or {}).get("id", "klt"))
    allowed = backend in CLASSICAL_BACKENDS or tab.allow_learned_deviation_checkbox.isChecked()
    reset = []
    for title, combo in (("Current profile", tab.preprocessing_profile_combo),
                         ("A configuration", tab.ab_profile_a_combo),
                         ("B configuration", tab.ab_profile_b_combo)):
        for i in range(combo.count()):
            combo.model().item(i).setEnabled(allowed or combo.itemData(i) == "off")
        if not allowed and combo.currentData() != "off":
            blocked = combo.blockSignals(True)
            combo.setCurrentIndex(combo.findData("off"))
            combo.blockSignals(blocked)
            reset.append(title)
    scale = tab.preprocessing_scale_combo
    for i in range(scale.count()):
        scale.model().item(i).setEnabled(allowed or scale.itemData(i) == 1.0)
    if not allowed and scale.currentData() != 1.0:
        blocked = scale.blockSignals(True)
        scale.setCurrentIndex(scale.findData(1.0))
        scale.blockSignals(blocked)
        reset.append("tracker-input scale")
    if reset:
        message = (f"Reset {', '.join(reset)} to Native input: experimental preprocessing for neural "
                   "trackers is not permitted. Check the permission box to enable it.")
        tab.input_permission_note.setText(message)
        tab.ab_input_permission_note.setText(message)
    elif allowed:
        tab.input_permission_note.setText("")
        tab.ab_input_permission_note.setText("")
    selected_plan = plan(tab)
    tab.processing_mode_status.setText(selected_plan["label"])
    tab.processing_mode_status.setToolTip(
        "Select model variants in Tracking backend. Forward-only corrections have no reverse "
        "consistency check; visibility is not an accuracy probability.")


def selected_profiles(tab):
    return {str(combo.currentData()) for combo in (
        tab.preprocessing_profile_combo, tab.ab_profile_a_combo, tab.ab_profile_b_combo)}
