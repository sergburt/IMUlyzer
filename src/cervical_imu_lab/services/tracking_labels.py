"""Compact saved-result names, independent of installed tracker runtimes."""

from .tracking_chronology import revision_date_label

BACKEND_LABELS = {
    "klt": "Enhanced KLT",
    "advanced_klt": "Advanced KLT",
    "offline_multipass_klt_ecc": "Offline Multipass KLT/ECC",
    "tapir": "TAPIR",
    "bootstapir": "BootsTAPIR",
    "tapir_online": "TAPIR Online",
    "bootstapir_online": "BootsTAPIR Online",
    "tapnext_base": "TAPNext",
    "bootstapnext": "BootsTAPNext",
    "tapnext": "TAPNext++",
    "cotracker3": "CoTracker3",
    "spatialtrackerv2": "SpatialTrackerV2",
}


def tracking_result_label(backend_id, mode, revision, *, series=""):
    """Name the saved backend, never the editor's currently selected algorithm."""
    algorithm = BACKEND_LABELS.get(backend_id, backend_id or "Unknown algorithm")
    direction = {"forward_only": "Forward-only", "forward_backward": "Forward/backward"}.get(mode, mode)
    return " · ".join(filter(None, (algorithm, direction, series, revision_date_label(revision))))
