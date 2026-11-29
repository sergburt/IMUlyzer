"""Save/load limits agree, including large incremental provenance manifests."""

import json
import zipfile
from dataclasses import replace

import numpy as np
import pytest
from test_model3d_multi_model import inputs

from cervical_imu_lab.video.model3d import workflow


@pytest.fixture
def bundle(tmp_path):
    tracking, request = inputs(tmp_path)
    return workflow.run_model3d_diagnostic_workflow(tracking, next(iter(request.models.values())))


def test_large_provenance_roundtrip_preserves_evidence_and_checks_identity(bundle, tmp_path):
    # A normal-length recording's incremental provenance exceeded the old 2 MB
    # manifest limit even though the writer successfully published the archive.
    poses = replace(bundle.poses, metadata={**bundle.poses.metadata, "provenance_fixture": "x" * 2_100_000})
    bundle = replace(bundle, poses=poses, overlap=replace(
        bundle.overlap, pose_series_sha256=poses.pose_series_sha256,
    ))
    path = workflow.save_model3d_bundle_zip(bundle, tmp_path / "large.zip")
    before = path.read_bytes()
    with zipfile.ZipFile(path) as archive:
        assert 2_000_000 < archive.getinfo("bundle_manifest.json").file_size < 32_000_000
        members = {name: archive.read(name) for name in archive.namelist()}
    restored = workflow.load_model3d_bundle_zip(
        path, expected_source_video_sha256=bundle.source_video_sha256, require_real_step_mesh=False,
    )
    assert restored.bundle_sha256 == bundle.bundle_sha256
    assert restored.poses.pose_series_sha256 == poses.pose_series_sha256
    assert restored.overlap.report_sha256 == bundle.overlap.report_sha256
    np.testing.assert_array_equal(restored.poses.model_matrices, poses.model_matrices)
    np.testing.assert_array_equal(restored.poses.measurement_valid, poses.measurement_valid)
    assert path.read_bytes() == before

    with pytest.raises(ValueError, match="another source video"):
        workflow.load_model3d_bundle_zip(path, expected_source_video_sha256="f" * 64,
                                         require_real_step_mesh=False)
    manifest = json.loads(members["bundle_manifest.json"])
    manifest["bundle_sha256"] = "0" * 64
    members["bundle_manifest.json"] = json.dumps(manifest).encode()
    tampered = tmp_path / "tampered.zip"
    with zipfile.ZipFile(tampered, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    with pytest.raises(ValueError, match="manifest hash"):
        workflow.load_model3d_bundle_zip(tampered, require_real_step_mesh=False)


@pytest.mark.parametrize("limit, message", [
    ("_MAX_BUNDLE_MANIFEST_BYTES", "manifest exceeds"),
    ("_MAX_BUNDLE_MEMBER_BYTES", "uncompressed-size"),
    ("_MAX_BUNDLE_TOTAL_BYTES", "uncompressed-size"),
])
def test_writer_and_reader_enforce_same_limits_atomically(bundle, tmp_path, monkeypatch, limit, message):
    path = workflow.save_model3d_bundle_zip(bundle, tmp_path / "existing.zip")
    before = path.read_bytes()
    with zipfile.ZipFile(path) as archive:
        sizes = {info.filename: info.file_size for info in archive.infolist()}
    boundary = {
        "_MAX_BUNDLE_MANIFEST_BYTES": sizes["bundle_manifest.json"],
        "_MAX_BUNDLE_MEMBER_BYTES": max(sizes.values()),
        "_MAX_BUNDLE_TOTAL_BYTES": sum(sizes.values()),
    }[limit]
    monkeypatch.setattr(workflow, limit, boundary)
    workflow._validate_bundle_sizes(sizes)  # Exactly at the limit is supported.
    monkeypatch.setattr(workflow, limit, boundary - 1)
    with pytest.raises(ValueError, match=message):
        workflow.load_model3d_bundle_zip(path, require_real_step_mesh=False)
    with pytest.raises(ValueError, match=message):
        workflow.save_model3d_bundle_zip(bundle, path)
    assert path.read_bytes() == before
    assert not list(tmp_path.glob(".existing.zip.*.tmp"))
    missing = tmp_path / "not-published.zip"
    with pytest.raises(ValueError, match=message):
        workflow.save_model3d_bundle_zip(bundle, missing)
    assert not missing.exists()
    assert not list(tmp_path.glob(".not-published.zip.*.tmp"))
