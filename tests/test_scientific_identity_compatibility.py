"""Golden identities captured using the pre-extraction implementation from Git HEAD.

Baseline commit: cd2bf515c08e1009168d691531115af35f35125c.
The constants were computed from the original stage14_publication helper source,
not the extracted implementation. Runtime checks need neither Git nor old modules.
"""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from cervical_imu_lab.services.models import EvidenceTier, RunMode, RunResult
from cervical_imu_lab.services.scientific_identity import _canonical_sha256, _result_sha256


@dataclass(frozen=True)
class ScientificTag:
    label: str
    values: tuple[float, ...]


def identity_payload():
    return {
        "finite": np.array([[-0.0, 1.25], [1e-8, 1e30]], dtype=np.float64),
        "missing": np.array([np.nan, np.inf, -np.inf]),
        "nested": {"tag": ScientificTag("tau-λ", (1.0, 2.0)), "path": Path("source.csv")},
        "unsigned": np.array([2**63 + 1], dtype=np.uint64),
        "scalar": np.array(3.5),
        "empty": np.empty((0, 2)),
    }


def identity_result():
    return RunResult(
        generation_id=7,
        run_id="FROZEN-RUN",
        mode=RunMode.COMMITTED,
        evidence_tier=EvidenceTier.DEMO,
        algorithm_name="Fixture",
        algorithm_version="1",
        frame="relative",
        position_unit="mm",
        angle_unit="deg",
        time_s=np.array([0.0, 0.1, 0.2]),
        positions=np.arange(18.0).reshape(3, 2, 3),
        orientations_deg=np.array([[0.0, 1.0], [2.0, np.nan], [4.0, 5.0]]),
        signal_series={"signal": np.array([1.0, 2.0, 3.0])},
        trial_series={"E1_1": np.array([1.0, 2.0, 3.0])},
        metrics={"score": 2.0},
        diagnostics={"tag": {"missing": np.nan}},
        parameters={"reference": "start", "enabled": True},
        context={"source": "fixed"},
        warnings=("missing remains missing",),
        arrays={"native": np.array([0.0, np.nan, 2.0])},
        source_hashes={"E1_1": "a" * 64},
    )


def test_canonical_identity_matches_pre_extraction_golden():
    assert (
        _canonical_sha256(identity_payload())
        == "6683598f805fa59c114e56db6fa078b84a6b289e732210023c8c09b665f83b76"
    )


def test_full_result_identity_matches_pre_extraction_golden():
    source = identity_result()
    assert _result_sha256(source) == "b8bce31303f96db0c9379401d0fb25c0ba4f0bcb82135025c8c5023240e5cea8"
    assert (
        _result_sha256(replace(source, warnings=("changed",)))
        != "b8bce31303f96db0c9379401d0fb25c0ba4f0bcb82135025c8c5023240e5cea8"
    )
