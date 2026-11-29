"""Deterministic serialization and provenance for known holder dimensions."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict
from typing import Any

from cervical_imu_lab.video.models import DEFAULT_SENSOR_IDS, HolderGeometryProfile

PROFILE_SCHEMA_VERSION = 1


def profile_to_dict(profile: HolderGeometryProfile) -> dict[str, Any]:
    output = asdict(profile)
    if profile.reference_edge_length_px is None:
        output.pop("reference_edge_length_px")
    output["schema_version"] = PROFILE_SCHEMA_VERSION
    output["units"] = "mm"
    output["sensor_ids"] = list(profile.sensor_ids)
    output["scale_evidence"] = "investigator-verified rigid rear-edge height"
    return output


def profile_from_dict(payload: Mapping[str, Any]) -> HolderGeometryProfile:
    if payload.get("units", "mm") != "mm":
        raise ValueError("holder geometry profiles must declare millimetres")
    version = int(payload.get("schema_version", PROFILE_SCHEMA_VERSION))
    if version != PROFILE_SCHEMA_VERSION:
        raise ValueError(f"unsupported holder geometry profile schema: {version}")
    return HolderGeometryProfile(
        name=str(payload.get("name", "")),
        edge_height_mm=float(payload["edge_height_mm"]),
        center_offset_parallel_mm=float(payload.get("center_offset_parallel_mm", 0.0)),
        center_offset_normal_mm=float(payload.get("center_offset_normal_mm", 0.0)),
        holder_pitch_mm=(
            None if payload.get("holder_pitch_mm") is None else float(payload["holder_pitch_mm"])
        ),
        facing_sign=int(payload.get("facing_sign", 1)),
        sensor_ids=tuple(payload.get("sensor_ids", DEFAULT_SENSOR_IDS)),
        description=str(payload.get("description", "")),
        reference_edge_length_px=payload.get("reference_edge_length_px"),
    )


def profile_json(profile: HolderGeometryProfile) -> str:
    return json.dumps(profile_to_dict(profile), sort_keys=True, separators=(",", ":"), allow_nan=False)


def profile_sha256(profile: HolderGeometryProfile) -> str:
    return hashlib.sha256(profile_json(profile).encode("utf-8")).hexdigest()


__all__ = [
    "HolderGeometryProfile",
    "PROFILE_SCHEMA_VERSION",
    "profile_from_dict",
    "profile_json",
    "profile_sha256",
    "profile_to_dict",
]
