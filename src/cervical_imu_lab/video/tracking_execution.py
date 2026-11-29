"""Automatic execution contract; a view setting cannot discard reviewed evidence."""

CLASSICAL_BACKENDS = frozenset({"klt", "advanced_klt", "offline_multipass_klt_ecc"})
REVIEWED_BACKENDS = CLASSICAL_BACKENDS | {"tapnext"}
CAUSAL_BACKENDS = frozenset({"tapir_online", "bootstapir_online", "tapnext_base", "bootstapnext"})


def execution_plan(backend_id, reviewed_frames=(), *, tapnext_correction_mode="forward_backward"):
    if tapnext_correction_mode not in ("forward_backward", "forward_only"):
        raise ValueError("Unsupported TAPNext correction mode")
    frames = tuple(sorted(int(frame) for frame in reviewed_frames))
    blocked = ""
    if frames and backend_id not in REVIEWED_BACKENDS:
        blocked = (f"{backend_id} cannot use later reviewed frames ({', '.join(map(str, frames))}). "
                   "Choose TAPNext++ or a reviewed-keyframe KLT backend; corrections will not be ignored.")
    causal = backend_id in CAUSAL_BACKENDS
    if backend_id == "tapnext" and tapnext_correction_mode == "forward_only":
        behavior = "reviewed_forward_only_holder_intervals"
        label = "Forward-only holder restarts; no reverse agreement check; baseline retained"
    elif backend_id == "tapnext" and frames:
        behavior = "reviewed_correction_passes"
        label = "Offline reviewed correction passes; uncorrected baseline retained"
    elif backend_id in CLASSICAL_BACKENDS and frames:
        behavior = "reviewed_bidirectional_tracking"
        label = "Offline reviewed-keyframe tracking / bounded forward–backward fusion"
    elif backend_id == "offline_multipass_klt_ecc":
        behavior = "offline_multipass"
        label = "Offline multipass tracking"
    elif backend_id in CLASSICAL_BACKENDS:
        behavior = "forward_tracking"
        label = "Forward tracking with frame-pair consistency checks; no later reviewed anchors"
    elif causal:
        behavior = "native_causal_model"
        label = "Native online/causal model variant, executed on the recorded interval"
    elif backend_id == "cotracker3":
        behavior = "native_windowed_online_model"
        label = "Native online windowed model on recorded frames; not a strict causal claim"
    else:
        behavior = "native_sequence_model"
        label = "Native sequence model; no reviewed correction passes"
    return {
        "policy": "backend_and_reviewed_frames_v1",
        "backend_id": backend_id,
        "tapnext_correction_mode": tapnext_correction_mode if backend_id == "tapnext" else None,
        "processing_mode": "causal_diagnostic" if causal else "offline_full_sequence",
        "execution_behavior": behavior,
        "reviewed_frames": frames,
        "reviewed_frames_used": frames if not blocked else (),
        "blocked_reason": blocked,
        "label": blocked or label,
    }
