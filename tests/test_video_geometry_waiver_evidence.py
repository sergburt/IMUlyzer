from __future__ import annotations

import base64
import hashlib
import json
from datetime import UTC, datetime

from cervical_imu_lab.video.geometry_validation import (
    GeometryWaiverEvidence,
    GeometryWaiverEvidenceKind,
    build_geometry_waiver_evidence_bundle,
    write_geometry_waiver_evidence_bundle,
)


def _bundle(tmp_path):
    source = json.dumps(
        {
            "instrument": "traceable-caliper-fixture",
            "factor": "holder_dimension_factor",
            "measurement_mm": 20.0,
            "expanded_uncertainty_mm": 0.1,
        },
        sort_keys=True,
    ).encode("utf-8")
    binding = (
        "Independent caliper measurements bound holder dimension within the declared "
        "protocol tolerance; this source is reviewed instead of omitting the factor silently."
    )
    payload = build_geometry_waiver_evidence_bundle(
        evidence_id="geometry-waiver-evidence-v1",
        created_at_utc=datetime(2026, 8, 27, 9, tzinfo=UTC),
        entries=(
            GeometryWaiverEvidence.from_bytes(
                factor_id="holder_dimension_factor",
                reason_code="physically_fixed_by_traceable_metrology",
                evidence_kind=GeometryWaiverEvidenceKind.INDEPENDENT_METROLOGY,
                factor_binding=binding,
                source_name="holder-caliper-measurement.json",
                source_media_type="application/json",
                content=source,
            ),
        ),
    )
    path = write_geometry_waiver_evidence_bundle(payload, tmp_path / "waiver.json")
    return path, payload


def test_geometry_waiver_evidence_is_factor_bound_and_byte_backed(tmp_path) -> None:
    path, payload = _bundle(tmp_path)
    assert json.loads(path.read_text(encoding="utf-8")) == payload
    assert {row["factor_id"] for row in payload["factor_evidence"]} == {"holder_dimension_factor"}
    row = payload["factor_evidence"][0]
    assert hashlib.sha256(base64.b64decode(row["source_content_base64"])).hexdigest() == (
        row["source_sha256"]
    )
