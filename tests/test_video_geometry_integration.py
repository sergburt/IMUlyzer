"""Scientific integration checks for workbook-independent metric holder geometry."""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from shutil import copy2
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from cervical_imu_lab.coordinate_frames import physiological_positions_xy
from cervical_imu_lab.core_adapter import CorpusWorkbenchAdapter
from cervical_imu_lab.domain import AnalysisConfig
from cervical_imu_lab.estimation.geometry_providers import (
    EXPECTED_SENSOR_IDS,
    DirectGeometryProvider,
    GeometryProvider,
    VideoHolderGeometryProvider,
    WorkbookGeometryProvider,
    sensor_geometry_from_centers,
)
from cervical_imu_lab.services import EvidenceTier, RunMode, RunRequest
from cervical_imu_lab.video.comparison import (
    compare_angle_series,
    compare_sensor_trajectories,
    external_angle_from_positions,
    holder_relative_positions,
)
from cervical_imu_lab.video.models import HolderEdge, HolderGeometryProfile, TrackingResult
from cervical_imu_lab.video.persistence import export_tracking_results
from cervical_imu_lab.video.rigid_holder import adjacent_spacing_mm, sensor_centers_mm

APP_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = APP_ROOT.parent
WORKBOOK_PATH = REPOSITORY_ROOT / "measurments" / "csv" / "initial_coordinates.xlsx"

# Workbook sensor centres after translating S8/C7 to zero and reflecting native
# downward-positive Y.  These are retained measured-model inputs, not invented
# holder dimensions or vertebral ground truth.
PHYSIOLOGICAL_CENTERS = {
    "S1": (-2.0, 167.0),
    "S2": (-1.0, 144.0),
    "S3": (2.0, 120.0),
    "S4": (7.0, 96.0),
    "S5": (12.0, 72.0),
    "S6": (9.0, 48.0),
    "S7": (5.0, 24.0),
    "S8": (0.0, 0.0),
}


def _metadata(**updates: object) -> dict[str, object]:
    values: dict[str, object] = {
        "units": "mm",
        "frame": "physiological",
        "source_video": "E1",
        "reference_frame_index": 42,
        "reference_frame": 42,
        "reference_timestamp_s": 0.,
        "reference_trial": "E1_1",
        "reference_timing": {"trial_id": "E1_1", "scale": 1., "offset_s": 0., "method": "test_manual"},
        "holder_profile": {
            "edge_height_mm": 10.0,
            "center_offset_normal_mm": 0.0,
        },
    }
    values.update(updates)
    return values


def _provider(**metadata: object) -> VideoHolderGeometryProvider:
    return VideoHolderGeometryProvider.from_centers_mm(
        PHYSIOLOGICAL_CENTERS,
        source_metadata=_metadata(**metadata),
    )


def _request(adapter: CorpusWorkbenchAdapter, *, generation: int = 1) -> RunRequest:
    values = {spec.key: spec.default for spec in adapter.parameter_specs()}
    values["preview_phase_samples"] = 101
    return RunRequest(
        generation_id=generation,
        mode=RunMode.PREVIEW,
        parameters=values,
        selected_trials=("E1_1",),
        active_trial="E1_1",
    )


def _geometry_output_positions(geometry) -> np.ndarray:
    native = np.asarray(
        [(coordinate.x_mm, coordinate.y_mm) for coordinate in geometry.base_to_tip()],
        dtype=np.float64,
    )
    return physiological_positions_xy(native[np.newaxis], 0)[0]


def test_workbook_provider_preserves_audited_geometry_and_legacy_source_identity() -> None:
    provider = WorkbookGeometryProvider(WORKBOOK_PATH)
    assert isinstance(provider, GeometryProvider)
    geometry = provider.get_geometry()
    assert geometry.base_sensor_id == "S8"
    assert geometry.sensor_ids == EXPECTED_SENSOR_IDS
    assert provider.source_hashes() == {"initial_coordinates.xlsx": geometry.source_sha256}
    assert provider.describe()["source_kind"] == "workbook"
    assert provider.describe()["independent_ground_truth"] is False
    expected = np.asarray(
        [PHYSIOLOGICAL_CENTERS[sensor_id] for sensor_id in reversed(EXPECTED_SENSOR_IDS)]
    )
    np.testing.assert_allclose(_geometry_output_positions(geometry), expected, atol=1e-12)


def test_physiological_metric_centers_are_reflected_exactly_once() -> None:
    geometry = sensor_geometry_from_centers(
        PHYSIOLOGICAL_CENTERS,
        source_metadata=_metadata(),
    )
    by_id = {coordinate.sensor_id: coordinate for coordinate in geometry.coordinates}
    assert by_id["S8"].x_mm == 0.0
    assert by_id["S8"].y_mm == 0.0
    assert by_id["S1"].x_mm == -2.0
    assert by_id["S1"].y_mm == -167.0
    output = _geometry_output_positions(geometry)
    expected = np.asarray(
        [PHYSIOLOGICAL_CENTERS[sensor_id] for sensor_id in reversed(EXPECTED_SENSOR_IDS)]
    )
    np.testing.assert_allclose(output, expected, atol=1e-12)
    assert output[-1, 1] > 0.0


def test_explicit_pixel_scale_and_image_frame_are_required_for_metric_conversion() -> None:
    pixels = {
        sensor_id: (300.0 + 2.0 * point[0], 500.0 - 2.0 * point[1])
        for sensor_id, point in PHYSIOLOGICAL_CENTERS.items()
    }
    geometry = sensor_geometry_from_centers(
        pixels,
        mm_per_px=0.5,
        source_metadata={"units": "px", "frame": "image"},
    )
    expected = np.asarray(
        [PHYSIOLOGICAL_CENTERS[sensor_id] for sensor_id in reversed(EXPECTED_SENSOR_IDS)]
    )
    np.testing.assert_allclose(_geometry_output_positions(geometry), expected, atol=1e-12)

    with pytest.raises(ValueError, match="pixel coordinates cannot be promoted"):
        sensor_geometry_from_centers(pixels, source_metadata={"frame": "image"})
    with pytest.raises(ValueError, match="already declared as millimetres"):
        sensor_geometry_from_centers(pixels, mm_per_px=0.5, source_metadata={"units": "mm"})


@pytest.mark.parametrize("scale", [0.0, -1.0, np.nan, np.inf, True])
def test_invalid_pixel_scales_are_rejected(scale: float) -> None:
    with pytest.raises(ValueError, match="strictly positive"):
        sensor_geometry_from_centers(
            PHYSIOLOGICAL_CENTERS,
            mm_per_px=scale,
            source_metadata={"units": "px", "frame": "image"},
        )


@pytest.mark.parametrize(
    ("replacement", "message"),
    [((np.nan, 1.0), "finite"), ((np.inf, 1.0), "finite"), ((1.0,), "two finite")],
)
def test_nonfinite_or_incomplete_sensor_coordinates_are_rejected(
    replacement: tuple[float, ...], message: str
) -> None:
    centers = dict(PHYSIOLOGICAL_CENTERS)
    centers["S1"] = replacement
    with pytest.raises(ValueError, match=message):
        sensor_geometry_from_centers(centers, source_metadata=_metadata())


def test_missing_unexpected_or_nonbase_sensor_mapping_is_rejected() -> None:
    missing = dict(PHYSIOLOGICAL_CENTERS)
    missing.pop("S4")
    with pytest.raises(ValueError, match="missing=.*S4"):
        sensor_geometry_from_centers(missing, source_metadata=_metadata())

    extra = dict(PHYSIOLOGICAL_CENTERS)
    extra["S9"] = (1.0, 1.0)
    with pytest.raises(ValueError, match="unexpected=.*S9"):
        sensor_geometry_from_centers(extra, source_metadata=_metadata())

    with pytest.raises(ValueError, match="S8/C7"):
        sensor_geometry_from_centers(PHYSIOLOGICAL_CENTERS, base="S1", source_metadata=_metadata())


def test_unknown_frame_and_pixel_metadata_cannot_be_silently_reinterpreted() -> None:
    with pytest.raises(ValueError, match="coordinate frame"):
        sensor_geometry_from_centers(
            PHYSIOLOGICAL_CENTERS,
            source_metadata=_metadata(frame="unverified-camera-world"),
        )
    with pytest.raises(ValueError, match="genuinely metric"):
        VideoHolderGeometryProvider.from_centers_mm(
            PHYSIOLOGICAL_CENTERS,
            source_metadata={"units": "px", "frame": "image"},
        )


def test_geometry_hash_is_deterministic_and_depends_on_annotations_and_holder_profile() -> None:
    first = sensor_geometry_from_centers(PHYSIOLOGICAL_CENTERS, source_metadata=_metadata())
    reversed_mapping = {
        sensor_id: PHYSIOLOGICAL_CENTERS[sensor_id] for sensor_id in reversed(EXPECTED_SENSOR_IDS)
    }
    second = sensor_geometry_from_centers(reversed_mapping, source_metadata=_metadata())
    changed_annotation = sensor_geometry_from_centers(
        PHYSIOLOGICAL_CENTERS,
        source_metadata=_metadata(reference_frame_index=43),
    )
    changed_profile = sensor_geometry_from_centers(
        PHYSIOLOGICAL_CENTERS,
        source_metadata=_metadata(holder_profile={"edge_height_mm": 11.0}),
    )
    assert first.source_sha256 == second.source_sha256
    assert first.source_sha256 != changed_annotation.source_sha256
    assert first.source_sha256 != changed_profile.source_sha256


def test_provider_metadata_is_deeply_immutable_and_source_hashes_are_truthful(
    tmp_path: Path,
) -> None:
    video = tmp_path / "retained.mp4"
    video.write_bytes(b"verified local video bytes")
    mutable_metadata = _metadata(
        source_video_path=str(video),
        annotation={"frame": 42, "labels": ["S1", "S8"]},
    )
    provider = VideoHolderGeometryProvider.from_centers_mm(
        PHYSIOLOGICAL_CENTERS,
        source_metadata=mutable_metadata,
    )
    identity = provider.cache_identity
    mutable_metadata["holder_profile"]["edge_height_mm"] = 999.0
    mutable_metadata["annotation"]["labels"].append("invented")
    assert provider.cache_identity == identity
    assert provider.source_metadata["holder_profile"]["edge_height_mm"] == 10.0
    assert provider.source_metadata["annotation"]["labels"] == ("S1", "S8")
    with pytest.raises(TypeError):
        provider.source_metadata["holder_profile"]["edge_height_mm"] = 100.0

    source_hashes = provider.source_hashes()
    assert source_hashes["source_video"] == sha256(b"verified local video bytes").hexdigest()
    assert source_hashes["initial_geometry"] == provider.sensor_geometry.source_sha256
    assert "holder_profile" in source_hashes
    assert "annotation" in source_hashes
    assert "initial_coordinates.xlsx" not in source_hashes
    assert provider.describe()["reference_posture_agreement_independent"] is False


def test_video_source_identity_is_snapshotted_and_cannot_drift_after_provider_creation(
    tmp_path: Path,
) -> None:
    video = tmp_path / "mutable-source.mp4"
    video.write_bytes(b"first observed source bytes")
    metadata = _metadata(source_video_path=str(video))
    first = VideoHolderGeometryProvider.from_centers_mm(
        PHYSIOLOGICAL_CENTERS,
        source_metadata=metadata,
    )
    first_identity = first.cache_identity
    first_hashes = first.source_hashes()
    expected_first = sha256(b"first observed source bytes").hexdigest()
    assert first_hashes["source_video"] == expected_first
    assert first.source_metadata["source_video_sha256"] == expected_first

    video.write_bytes(b"different replacement source bytes")
    assert first.cache_identity == first_identity
    assert first.source_hashes() == first_hashes

    second = VideoHolderGeometryProvider.from_centers_mm(
        PHYSIOLOGICAL_CENTERS,
        source_metadata=metadata,
    )
    assert second.source_hashes()["source_video"] == sha256(
        b"different replacement source bytes"
    ).hexdigest()
    assert second.cache_identity != first.cache_identity


def test_conflicting_declared_and_observed_video_hash_is_rejected(tmp_path: Path) -> None:
    video = tmp_path / "source.mp4"
    video.write_bytes(b"observed")
    with pytest.raises(ValueError, match="differs from the referenced local file"):
        VideoHolderGeometryProvider.from_centers_mm(
            PHYSIOLOGICAL_CENTERS,
            source_metadata=_metadata(
                source_video_path=str(video),
                source_video_sha256="0" * 64,
            ),
        )


@pytest.mark.parametrize(
    ("reference_posture", "declared"),
    [("extension", True), ("flexion", True), ("unknown", False)],
)
def test_video_reference_posture_is_explicit_but_not_independently_verified(
    reference_posture: str, declared: bool
) -> None:
    provider = _provider(reference_posture=reference_posture)
    description = provider.describe()
    assert description["reference_posture"] == reference_posture
    assert description["reference_posture_declared"] is declared
    assert description["reference_posture_independently_verified"] is False


def test_unspecified_video_reference_posture_remains_unknown() -> None:
    description = _provider().describe()
    assert description["reference_posture"] == "unknown"
    assert description["reference_posture_declared"] is False


def test_unsupported_video_reference_posture_is_rejected() -> None:
    with pytest.raises(ValueError, match="reference_posture"):
        _provider(reference_posture="presumed extension")


def test_rigid_holder_profile_pipeline_reproduces_measured_sensor_geometry() -> None:
    profile = HolderGeometryProfile(name="verified synthetic fixture", edge_height_mm=10.0)
    edges = tuple(
        HolderEdge(
            sensor_id=sensor_id,
            lower_xy=(300.0 + point[0], 500.0 - point[1] + 5.0),
            upper_xy=(300.0 + point[0], 500.0 - point[1] - 5.0),
        )
        for sensor_id, point in PHYSIOLOGICAL_CENTERS.items()
    )
    centers = sensor_centers_mm(edges, profile, base_sensor_id="S8", y_up=True)
    provider = VideoHolderGeometryProvider.from_centers_mm(centers, source_metadata=_metadata())
    expected = np.asarray(
        [PHYSIOLOGICAL_CENTERS[sensor_id] for sensor_id in reversed(EXPECTED_SENSOR_IDS)]
    )
    np.testing.assert_allclose(_geometry_output_positions(provider.sensor_geometry), expected, atol=1e-12)

    # Nominal vertical pitch cannot replace actual Euclidean neighbour distance
    # when holders have horizontal offsets.
    observed_spacing = adjacent_spacing_mm(centers, EXPECTED_SENSOR_IDS)
    assert observed_spacing[0] == pytest.approx(np.hypot(1.0, 23.0))
    assert observed_spacing[-1] == pytest.approx(np.hypot(5.0, 24.0))
    assert not np.allclose(observed_spacing, 24.0)


def test_adapter_accepts_valid_video_geometry_when_no_coordinate_workbook_exists(
    tmp_path: Path,
) -> None:
    provider = _provider()
    adapter = CorpusWorkbenchAdapter(
        tmp_path,
        app_root=APP_ROOT,
        geometry_provider=provider,
    )
    assert adapter.get_geometry_provider() is provider
    assert adapter.current_geometry_metadata()["source_kind"] == "video_holder_geometry"
    assert not adapter.geometry_path.exists()
    with pytest.raises(FileNotFoundError, match="coordinate workbook is missing"):
        adapter.reset_geometry_provider()
    with pytest.raises(FileNotFoundError, match="coordinate workbook is missing"):
        CorpusWorkbenchAdapter(tmp_path, app_root=APP_ROOT)


def test_direct_workbook_sensor_geometry_preserves_its_actual_workbook_source() -> None:
    workbook = WorkbookGeometryProvider(WORKBOOK_PATH)
    adapter = CorpusWorkbenchAdapter(
        REPOSITORY_ROOT,
        app_root=APP_ROOT,
        geometry_provider=workbook.get_geometry(),
    )
    provider = adapter.get_geometry_provider()
    assert isinstance(provider, WorkbookGeometryProvider)
    assert provider.source_kind == "workbook"
    assert adapter.current_geometry_metadata()["video_role"] == "none"
    assert "initial_coordinates.xlsx" in provider.source_hashes()


def test_external_workbook_geometry_is_direct_even_if_its_bytes_match_audited_corpus(
    tmp_path: Path,
) -> None:
    external_workbook = tmp_path / "independently-supplied-coordinates.xlsx"
    copy2(WORKBOOK_PATH, external_workbook)
    external_geometry = WorkbookGeometryProvider(external_workbook).get_geometry()
    adapter = CorpusWorkbenchAdapter(
        REPOSITORY_ROOT,
        app_root=APP_ROOT,
        geometry_provider=external_geometry,
    )

    provider = adapter.get_geometry_provider()
    assert isinstance(provider, DirectGeometryProvider)
    assert provider.source_kind == "direct_external_geometry"
    assert provider.describe()["source_path"] == str(external_workbook)
    assert provider.source_hashes()["direct_source_file"] == external_geometry.source_sha256
    assert "initial_coordinates.xlsx" not in provider.source_hashes()

    config = AnalysisConfig(base_sensor_id="S8")
    analysis = adapter._analysis("E1_1", config)
    adapter._verify_manifest_hash("E1_1", analysis)
    assert "initial_geometry" in analysis.provenance.source_hashes
    assert "coordinate_workbook" not in analysis.provenance.source_hashes


def test_direct_in_memory_geometry_is_not_falsely_described_as_video() -> None:
    original = replace(_provider().sensor_geometry, source_path="", source_sha256="")
    adapter = CorpusWorkbenchAdapter(
        REPOSITORY_ROOT,
        app_root=APP_ROOT,
        geometry_provider=original,
    )
    provider = adapter.get_geometry_provider()
    assert isinstance(provider, DirectGeometryProvider)
    metadata = adapter.current_geometry_metadata()
    assert metadata["source_kind"] == "direct_external_geometry"
    assert metadata["source_role"] == "explicit investigator-supplied initial SensorGeometry"
    assert metadata["video_role"] == "none"
    assert metadata["independent_ground_truth"] is False
    assert set(provider.source_hashes()) == {"initial_geometry", "direct_geometry_metadata"}
    assert provider.get_geometry().source_path.startswith("direct-external-geometry://")

    request = _request(adapter)
    warnings = adapter._warnings({}, request, request.parameters, geometry_provider=provider)
    assert any("supplied directly" in warning for warning in warnings)
    assert any("externally supplied direct" in warning for warning in warnings)
    assert not any("selected video-holder" in warning for warning in warnings)


def test_modified_workbook_geometry_is_direct_not_a_falsely_verified_workbook() -> None:
    original = WorkbookGeometryProvider(WORKBOOK_PATH).get_geometry()
    coordinates = list(original.coordinates)
    coordinates[0] = replace(coordinates[0], x_mm=coordinates[0].x_mm + 2.0)
    modified = replace(original, coordinates=tuple(coordinates))
    adapter = CorpusWorkbenchAdapter(
        REPOSITORY_ROOT,
        app_root=APP_ROOT,
        geometry_provider=modified,
    )
    provider = adapter.get_geometry_provider()
    assert isinstance(provider, DirectGeometryProvider)
    assert provider.source_kind == "direct_external_geometry"
    assert provider.source_hashes()["direct_source_file"] == original.source_sha256
    assert provider.source_hashes()["initial_geometry"] != original.source_sha256
    assert provider.describe()["source_path"] == str(WORKBOOK_PATH)
    assert not provider.get_geometry().source_path.endswith(".xlsx")

    config = AnalysisConfig(base_sensor_id="S8")
    analysis = adapter._analysis("E1_1", config)
    assert "initial_geometry" in analysis.provenance.source_hashes
    assert "coordinate_workbook" not in analysis.provenance.source_hashes


def test_adapter_provider_switch_invalidates_cached_results_and_separates_sources(
    monkeypatch,
) -> None:
    adapter = CorpusWorkbenchAdapter(REPOSITORY_ROOT, app_root=APP_ROOT)
    calls: list[str] = []

    def fake_analyze(_path, geometry, _config):
        calls.append(geometry.source_sha256)
        return SimpleNamespace(geometry=geometry)

    monkeypatch.setattr("cervical_imu_lab.core_adapter.analyze_trial", fake_analyze)
    config = AnalysisConfig(base_sensor_id="S8")
    first = adapter._analysis("E1_1", config)
    assert adapter._analysis("E1_1", config) is first
    assert len(calls) == 1

    info = adapter.use_video_geometry(PHYSIOLOGICAL_CENTERS, metadata=_metadata())
    assert info["source_kind"] == "video_holder_geometry"
    second = adapter._analysis("E1_1", config)
    assert second is not first
    assert adapter._analysis("E1_1", config) is second
    assert len(calls) == 2
    assert calls[0] != calls[1]

    # Annotation identity remains part of the cache/source even for equal points.
    adapter.use_video_geometry(PHYSIOLOGICAL_CENTERS, metadata=_metadata(reference_frame_index=43))
    third = adapter._analysis("E1_1", config)
    assert third is not second
    assert calls[2] != calls[1]

    adapter.reset_geometry_provider()
    assert adapter.current_geometry_metadata()["source_kind"] == "workbook"
    adapter._analysis("E1_1", config)
    assert len(calls) == 4
    assert calls[3] == calls[0]


def test_manifest_hash_checks_workbook_only_while_always_checking_csv_identity() -> None:
    adapter = CorpusWorkbenchAdapter(REPOSITORY_ROOT, app_root=APP_ROOT)
    workbook_provider = adapter.get_geometry_provider()
    expected_csv_hash = adapter._entries["E1_1"]["source_csv"]["sha256"]
    altered_geometry = replace(workbook_provider.get_geometry(), source_sha256="0" * 64)
    analysis = SimpleNamespace(
        recording=SimpleNamespace(source_sha256=expected_csv_hash),
        geometry=altered_geometry,
    )
    with pytest.raises(ValueError, match="workbook source hash"):
        adapter._verify_manifest_hash("E1_1", analysis, geometry_provider=workbook_provider)

    video_provider = _provider()
    video_analysis = SimpleNamespace(
        recording=SimpleNamespace(source_sha256=expected_csv_hash),
        geometry=video_provider.sensor_geometry,
    )
    adapter._verify_manifest_hash("E1_1", video_analysis, geometry_provider=video_provider)

    invalid_csv = SimpleNamespace(
        recording=SimpleNamespace(source_sha256="0" * 64),
        geometry=video_provider.sensor_geometry,
    )
    with pytest.raises(ValueError, match="source hash differs"):
        adapter._verify_manifest_hash("E1_1", invalid_csv, geometry_provider=video_provider)


def test_real_trial_video_geometry_is_coordinate_equivalent_and_not_called_ground_truth() -> None:
    workbook_adapter = CorpusWorkbenchAdapter(REPOSITORY_ROOT, app_root=APP_ROOT)
    workbook = workbook_adapter.compute(_request(workbook_adapter), Event(), lambda *_args: None)

    video_adapter = CorpusWorkbenchAdapter(
        REPOSITORY_ROOT,
        app_root=APP_ROOT,
        geometry_provider=_provider(),
    )
    result = video_adapter.compute(_request(video_adapter), Event(), lambda *_args: None)

    np.testing.assert_allclose(result.positions, workbook.positions, atol=1e-9)
    np.testing.assert_allclose(result.orientations_deg, workbook.orientations_deg, atol=1e-9)
    assert result.positions[0, 0].tolist() == [0.0, 0.0, 0.0]
    assert result.positions[0, -1, 1] == pytest.approx(167.0)
    assert result.run_id != workbook.run_id
    assert result.evidence_tier is EvidenceTier.EXPLORATORY
    assert result.diagnostics["model_source"] == "video_holder_geometry"
    assert result.diagnostics["initial_geometry"]["independent_ground_truth"] is False
    assert result.diagnostics["initial_geometry"]["reference_posture_agreement_independent"] is False
    assert "not independent optical ground truth" in result.diagnostics["video_status"]
    assert "initial_geometry" in result.source_hashes
    assert "holder_profile" in result.source_hashes
    assert "initial_coordinates.xlsx" not in result.source_hashes
    assert "initial_coordinates.xlsx" in workbook.source_hashes
    assert any("reference-posture agreement" in warning for warning in result.warnings)
    assert any("not independently camera-calibrated ground truth" in warning for warning in result.warnings)

    config = AnalysisConfig(base_sensor_id="S8")
    video_analysis = video_adapter._analysis("E1_1", config)
    assert "initial_geometry" in video_analysis.provenance.source_hashes
    assert "coordinate_workbook" not in video_analysis.provenance.source_hashes

    workbook_analysis = workbook_adapter._analysis("E1_1", config)
    assert "coordinate_workbook" in workbook_analysis.provenance.source_hashes
    assert "initial_geometry" not in workbook_analysis.provenance.source_hashes


@pytest.mark.parametrize(
    ("reference_posture", "expected_fragment"),
    [
        ("extension", "mapped posture: extension"),
        ("flexion", "mapped posture: flexion"),
        ("unknown", "mapped posture: unknown"),
    ],
)
def test_direction_aware_geometry_reference_warns_about_actual_declared_posture(
    reference_posture: str, expected_fragment: str
) -> None:
    adapter = CorpusWorkbenchAdapter(
        REPOSITORY_ROOT,
        app_root=APP_ROOT,
        geometry_provider=_provider(reference_posture=reference_posture),
    )
    request = _request(adapter)
    warnings = adapter._warnings(
        {},
        request,
        request.parameters,
        geometry_provider=adapter.get_geometry_provider(),
    )
    assert any(expected_fragment in warning for warning in warnings)


def test_video_chain_angle_must_use_same_definition_as_the_imu_comparison() -> None:
    adapter = CorpusWorkbenchAdapter(REPOSITORY_ROOT, app_root=APP_ROOT)
    result = adapter.compute(_request(adapter), Event(), lambda *_args: None)
    imu_ids = tuple(result.diagnostics["sensor_ids"])
    assert imu_ids == tuple(reversed(EXPECTED_SENSOR_IDS))

    imu_chain_angle = external_angle_from_positions(result.positions[:, :, :2], imu_ids)
    video_order = [imu_ids.index(sensor_id) for sensor_id in EXPECTED_SENSOR_IDS]
    video_chain_angle = external_angle_from_positions(
        result.positions[:, video_order, :2], EXPECTED_SENSOR_IDS
    )
    comparison = compare_angle_series(
        result.time_s,
        imu_chain_angle,
        result.time_s,
        video_chain_angle,
    )
    assert comparison.summary.rmse == pytest.approx(0.0, abs=1e-10)
    assert comparison.summary.bias == pytest.approx(0.0, abs=1e-10)

    # The legacy published angle uses smoothed model node tangents.  It remains
    # scientifically useful, but comparing it with observed endpoint-link
    # tangents creates a non-zero difference for the *same* exact trajectory.
    model_angle = next(
        np.asarray(values, dtype=np.float64)
        for label, values in result.signal_series.items()
        if "external-angle" in label.lower()
    )
    definition_only_rmse = float(np.sqrt(np.mean(np.square(model_angle - imu_chain_angle))))
    assert definition_only_rmse > 1.0
    assert float(np.max(np.abs(model_angle - imu_chain_angle))) > 2.0


def test_extension_trial_spatial_agreement_requires_end_reference_and_sensor_identity_order(
    tmp_path: Path,
) -> None:
    adapter = CorpusWorkbenchAdapter(REPOSITORY_ROOT, app_root=APP_ROOT)
    request = replace(_request(adapter), selected_trials=("E1_2",), active_trial="E1_2")
    result = adapter.compute(request, Event(), lambda *_args: None)
    summary = result.diagnostics["per_trial_summary"]["E1_2"]
    assert summary["direction"] == "flexion_to_extension"
    assert summary["curve_reference_sample"] == "end"

    imu_ids = tuple(result.diagnostics["sensor_ids"])
    video_ids = EXPECTED_SENSOR_IDS
    video_order = [imu_ids.index(sensor_id) for sensor_id in video_ids]
    true_positions = np.asarray(result.positions[:, video_order, :2], dtype=np.float64)
    frames, sensor_count, _ = true_positions.shape

    # Synthesize image observations of the *same* actual F->E reconstruction
    # while the C7 holder rotates globally by 0.32 rad.  Its extension endpoint
    # is the body-frame reference, not the chronological flexion-start frame.
    base_rotation = np.linspace(0.32, 0.0, frames)
    cosine, sine = np.cos(base_rotation), np.sin(base_rotation)
    global_positions = np.empty_like(true_positions)
    global_positions[..., 0] = (
        true_positions[..., 0] * cosine[:, None] - true_positions[..., 1] * sine[:, None]
    )
    global_positions[..., 1] = (
        true_positions[..., 0] * sine[:, None] + true_positions[..., 1] * cosine[:, None]
    )
    origin = np.column_stack((350.0 + np.arange(frames), 550.0 - np.arange(frames) * 0.25))
    centers = np.empty_like(global_positions)
    centers[..., 0] = global_positions[..., 0] + origin[:, None, 0]
    centers[..., 1] = origin[:, None, 1] - global_positions[..., 1]

    image_orientation = -np.pi / 2.0 - base_rotation
    edge_vectors = 20.0 * np.column_stack((np.cos(image_orientation), np.sin(image_orientation)))
    endpoints = np.empty((frames, sensor_count, 2, 2), dtype=np.float64)
    endpoints[:, :, 0, :] = centers - edge_vectors[:, None, :] * 0.5
    endpoints[:, :, 1, :] = centers + edge_vectors[:, None, :] * 0.5
    profile = HolderGeometryProfile(name="verified synthetic end-anchor fixture", edge_height_mm=20.0)
    tracking = TrackingResult(
        backend_id="synthetic_known_rotation",
        sensor_ids=video_ids,
        frame_indices=np.arange(frames, dtype=np.int64),
        timestamps_s=np.asarray(result.time_s, dtype=np.float64),
        endpoints_xy=endpoints,
        centers_xy=centers,
        orientation_rad=np.repeat(image_orientation[:, None], sensor_count, axis=1),
        confidence=np.ones((frames, sensor_count), dtype=np.float64),
        valid=np.ones((frames, sensor_count), dtype=bool),
        profile=profile,
    )

    matched_reference = holder_relative_positions(tracking, profile, reference_index=frames - 1)
    np.testing.assert_allclose(matched_reference, true_positions, atol=1e-9)
    wrong_profile = replace(profile, edge_height_mm=profile.edge_height_mm * 1.1)
    with pytest.raises(ValueError, match="profile differs"):
        holder_relative_positions(tracking, wrong_profile, reference_index=frames - 1)
    matched = compare_sensor_trajectories(
        result.time_s,
        true_positions,
        tracking.timestamps_s,
        matched_reference,
        video_ids,
    )
    assert matched.per_sensor["S1"].rmse == pytest.approx(0.0, abs=1e-9)

    wrong_start_reference = holder_relative_positions(tracking, profile, reference_index=0)
    start_anchored = compare_sensor_trajectories(
        result.time_s,
        true_positions,
        tracking.timestamps_s,
        wrong_start_reference,
        video_ids,
    )
    assert start_anchored.per_sensor["S1"].rmse > 35.0

    # RunResult uses base->tip, but KLT uses S1->S8.  Treating array columns as
    # identities without reordering manufactures another large disagreement.
    mismatched_ids = compare_sensor_trajectories(
        result.time_s,
        np.asarray(result.positions[:, :, :2]),
        tracking.timestamps_s,
        matched_reference,
        video_ids,
    )
    assert mismatched_ids.per_sensor["S1"].rmse > 130.0

    paired_angles = external_angle_from_positions(
        true_positions,
        video_ids,
        reference_index=frames - 1,
    )
    angle_agreement = compare_angle_series(
        result.time_s,
        paired_angles,
        tracking.timestamps_s,
        paired_angles,
    )
    exports = export_tracking_results(
        tmp_path / "flexion-to-extension",
        tracking,
        comparison=angle_agreement,
        sensor_comparison=matched,
        reference_index=frames - 1,
        x_anterior_sign=1,
    )
    with np.load(exports["arrays"]) as arrays:
        exported_positions = arrays["s8_relative_positions_mm"]
    np.testing.assert_allclose(exported_positions, true_positions, atol=1e-9)
    assert external_angle_from_positions(
        exported_positions,
        video_ids,
        reference_index=frames - 1,
    )[-1] == pytest.approx(0.0, abs=1e-10)
    provenance = json.loads(exports["provenance"].read_text(encoding="utf-8"))
    frame_metadata = provenance["physiological_frame"]
    assert frame_metadata["body_reference_index"] == frames - 1
    assert frame_metadata["body_reference_frame_index"] == frames - 1
    assert frame_metadata["body_reference_timestamp_s"] == pytest.approx(result.time_s[-1])
    assert frame_metadata["x_anterior_sign"] == 1
    assert exports["trajectory_figure"].is_file()
    assert exports["angle_disagreement_figure"].is_file()
    assert exports["sensor_disagreement_figure"].is_file()
    with exports["observations"].open(newline="", encoding="utf-8") as handle:
        first_s1 = next(row for row in csv.DictReader(handle) if row["sensor_id"] == "S1")
    np.testing.assert_allclose(
        (float(first_s1["s8_relative_x_mm"]), float(first_s1["s8_relative_y_mm"])),
        true_positions[0, video_ids.index("S1")],
        atol=1e-9,
    )

    mirrored_centers = centers.copy()
    mirrored_centers[..., 0] = 700.0 - mirrored_centers[..., 0]
    mirrored_endpoints = endpoints.copy()
    mirrored_endpoints[..., 0] = 700.0 - mirrored_endpoints[..., 0]
    mirrored_edges = mirrored_endpoints[:, :, 1] - mirrored_endpoints[:, :, 0]
    mirrored = replace(
        tracking,
        centers_xy=mirrored_centers,
        endpoints_xy=mirrored_endpoints,
        orientation_rad=np.arctan2(mirrored_edges[..., 1], mirrored_edges[..., 0]),
    )
    mirrored_exports = export_tracking_results(
        tmp_path / "mirrored-flexion-to-extension",
        mirrored,
        reference_index=frames - 1,
        x_anterior_sign=-1,
        include_figures=False,
    )
    with np.load(mirrored_exports["arrays"]) as arrays:
        np.testing.assert_allclose(arrays["s8_relative_positions_mm"], true_positions, atol=1e-9)
    mirrored_provenance = json.loads(mirrored_exports["provenance"].read_text(encoding="utf-8"))
    assert mirrored_provenance["physiological_frame"]["x_anterior_sign"] == -1
