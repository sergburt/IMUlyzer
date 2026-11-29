"""Backend applicability is presentation-only; values survive backend switches."""

from PySide6.QtWidgets import QFormLayout


def refresh(tab, backend_id, *, reviewed, klt, smoothing):
    def show(name, visible):
        widget = getattr(tab, name, None)
        if widget is None:
            return
        # Follow the control's owner, including detached/reparented setup cards.
        # Merely showing a field in a hidden form row leaves its label/layout stale.
        owner = widget.parentWidget() or tab
        forms = owner.findChildren(QFormLayout)
        for form in forms:
            row, _role = form.getWidgetPosition(widget)
            if row >= 0:
                form.setRowVisible(row, visible)
                return
        widget.setVisible(visible)

    for name in ("patch_feature_spin", "patch_depth_spin", "dense_edge_refinement_checkbox"):
        show(name, klt)
    for name in ("reference_lock_checkbox", "reference_interval_spin"):
        show(name, backend_id == "klt")
    show("use_temporal_smoothing_checkbox", smoothing)
    show("multipass_representation_combo", backend_id == "offline_multipass_klt_ecc")
    show("tapnext_representation_combo", backend_id == "tapnext" and tab._tapnext_has_corrections())
    show("pass_cache_checkbox", backend_id == "tapnext")
    show("correction_mode_combo", backend_id == "tapnext")
    show("tracking_revision_combo", backend_id == "tapnext")
    for name in ("add_keyframe_button", "remove_keyframe_button", "keyframe_status"):
        show(name, reviewed)
    from cervical_imu_lab.video.preprocessing import MODEL_INPUT_RESOLUTIONS_BY_BACKEND

    show("model_input_resolution_combo", bool(MODEL_INPUT_RESOLUTIONS_BY_BACKEND.get(backend_id)))
    classical = backend_id in {"klt", "advanced_klt", "offline_multipass_klt_ecc"}
    show("allow_learned_deviation_checkbox", not classical)
    from .video_tracking_input import selected_profiles

    profiles = selected_profiles(tab)
    custom = bool(profiles & {"classical_clahe", "classical_denoise_clahe", "classical_gradient"})
    show("custom_preprocessing_checkbox", custom)
    overrides = custom and tab.custom_preprocessing_checkbox.isChecked()
    for name in ("clahe_clip_spin", "clahe_tile_spin"):
        show(name, overrides and bool(profiles & {"classical_clahe", "classical_denoise_clahe"}))
    show("denoise_sigma_spin", overrides and "classical_denoise_clahe" in profiles)
