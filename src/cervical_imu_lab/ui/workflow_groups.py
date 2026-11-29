"""Tab-level presentation of existing independently reviewed workflow checks."""

GROUPS = {
    "sessions": ("runs",),
    "data_qc": ("project", "calibration"),
    "processing": ("algorithm",),
    "video": ("video_tracking",),
    "model3d": ("model3d",),
    "methods": ("imu_comparison",),
    "analysis": ("analysis", "overlay", "differences"),
}
TITLES = dict(
    zip(
        GROUPS,
        ("Sessions", "Data", "Processing", "Video", "3D", "Methods", "Analysis"),
        strict=True,
    )
)


def grouped_steps(steps):
    lookup = {step["key"]: step for step in steps}
    grouped = []
    for group, keys in GROUPS.items():
        children = [lookup[key] for key in keys if key in lookup]
        if not children:
            continue
        required = [child for child in children if child.get("required", True)]
        statuses = {child["status"] for child in required}
        status = (
            "not_required"
            if not required
            else (
                "complete"
                if statuses == {"complete"}
                else next(
                    (
                        state
                        for state in (
                            "needs_update",
                            "blocked",
                            "unverified",
                            "deferred",
                            "in_progress",
                            "not_started",
                            "awaiting_review",
                        )
                        if state in statuses
                    ),
                    "not_started",
                )
            )
        )
        target = next((child for child in required if child["status"] != "complete"), children[0])
        grouped.append(
            dict(
                key=group,
                title=TITLES[group],
                tab_id=target.get("tab_id", target["key"]),
                status=status,
                required=bool(required),
                keys=tuple(child["key"] for child in children),
                required_keys=tuple(child["key"] for child in required),
                detail="\n".join(
                    f"{child['title']}: {child['status'].replace('_', ' ')}. {child.get('detail', '')}"
                    for child in children
                ),
            )
        )
    return grouped
