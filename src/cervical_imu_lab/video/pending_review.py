"""Compare editable correction references with immutable tracking inputs."""

from collections.abc import Mapping

from .measurement_dataset import json_safe


def review_context(video):
    return json_safe({
        "video_sha256": video._video_sha256,
        "reference_frame": video._annotation_frame_index,
        "manual_references": video._corrections,
    })


def _references(context):
    result = {}
    for frame, holders in (context.get("manual_references") or {}).items():
        if int(frame) == context.get("reference_frame"):
            continue
        for sensor, entry in holders.items():
            if (not entry.get("reviewed_keyframe", False)
                    and entry.get("source") != "investigator_manual_keyframe_draft"):
                continue  # An automatic overlay is not an editable correction reference.
            result[(int(frame), sensor)] = json_safe({
                key: entry.get(key, default) for key, default in (
                    ("lower_xy", None), ("upper_xy", None), ("visible", True),
                    ("reviewed_keyframe", False),
                )
            })
    return result


def pending_review(tracking_metadata, context):
    """No inference from predicted coordinates; missing frozen inputs remain unknown."""
    record = tracking_metadata.get("tracking_revision", {})
    frozen = record.get("inputs")
    current = _references(context)
    if not isinstance(frozen, Mapping):
        return {"status": "unknown", "changed_frames": [], "draft_frames": [],
                "message": "Correction inclusion unverified: this revision has no frozen manual references."}
    old = _references(frozen)
    changed = sorted({frame for frame, sensor in old.keys() | current.keys()
                      if old.get((frame, sensor)) != current.get((frame, sensor))})
    drafts = sorted({frame for (frame, _), row in current.items() if not row["reviewed_keyframe"]})
    stop = frozen.get("stop_frame")
    outside = sorted({frame for frame, _ in current if stop is not None and frame > int(stop)})
    message = ""
    if changed:
        message = (
            "Pending retracking — manual references differ at frame(s) " + ", ".join(map(str, changed)) + "."
        )
    if drafts:
        message += " Unreviewed manual drafts at frame(s) " + ", ".join(map(str, drafts)) + "."
    if outside:
        message += " References outside the saved tracking range: " + ", ".join(map(str, outside)) + "."
    return {"status": "pending" if changed or drafts or outside else "included", "changed_frames": changed,
            "draft_frames": drafts, "message": message.strip()}
