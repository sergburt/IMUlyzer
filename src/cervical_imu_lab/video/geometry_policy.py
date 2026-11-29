"""One explicit policy for measured versus applied holder-centre offsets.

Measured profiles are never edited: effective profiles are calculation inputs.
Legacy evidence without an application flag retains its historical profile;
uncertainty callers may request ``default=None`` to require an explicit flag.
"""

from collections.abc import Mapping
from dataclasses import replace

POLICY = "measured_sensor_centre_offsets_v1"
OFFSET_FIELDS = ("center_offset_parallel_mm", "center_offset_normal_mm")


def effective_profile(profile, use_offsets: bool):
    """Return a separate effective profile while preserving measured provenance."""
    if not isinstance(use_offsets, bool):
        raise ValueError("sensor_center_offset_applied must be boolean")
    if isinstance(profile, Mapping):
        return {**profile, **({key: 0.0 for key in OFFSET_FIELDS} if not use_offsets else {})}
    return profile if use_offsets else replace(profile, **dict.fromkeys(OFFSET_FIELDS, 0.0))


def revision_uses_offsets(metadata, mapped=None, *, default=True):
    """Read only frozen evidence; reject conflicting explicit application flags."""
    inputs = (metadata.get("tracking_revision") or {}).get("inputs") or {}
    sources = (inputs, metadata.get("offline_workbench_run") or {}, mapped or {})
    flags = [source["sensor_center_offset_applied"] for source in sources
             if "sensor_center_offset_applied" in source]
    if any(not isinstance(flag, bool) for flag in flags):
        raise ValueError("sensor_center_offset_applied must be boolean")
    if flags and any(flag != flags[0] for flag in flags):
        raise ValueError("Conflicting saved sensor_center_offset_applied policies; retrack")
    return flags[0] if flags else default


def mapping_matches(saved, current, metadata):
    """Compare old/new frozen mapping schemas without modifying either snapshot."""
    from .measurement_dataset import json_safe

    if not saved or not current:
        return False
    saved, current = json_safe(saved), json_safe(current)
    optional = ("effective_profile", "sensor_center_offset_applied", "geometry_policy")
    if {k: v for k, v in saved.items() if k not in optional} != {
        k: v for k, v in current.items() if k not in optional
    }:
        return False
    try:
        applied = revision_uses_offsets(metadata, saved)
        if applied != current.get("sensor_center_offset_applied", True):
            return False
        for mapping in (saved, current):
            if mapping.get("geometry_policy", POLICY) != POLICY:
                return False
            if "effective_profile" in mapping and mapping["effective_profile"] != effective_profile(
                mapping["profile"], applied
            ):
                return False
    except (KeyError, ValueError):
        return False
    return True
