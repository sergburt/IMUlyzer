"""Stage A/D source, coordinate, preprocessing, and provenance invariants."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cervical_imu_lab.video.io import (
    DecodeRepresentation,
    VideoFrame,
    VideoMetadata,
    VideoReader,
    discover_corpus_sources,
)
from cervical_imu_lab.video.preprocessing import (
    FramePreprocessor,
    PreparedFrameCache,
    PreprocessingConfig,
    PreprocessingProfile,
    PreprocessingStep,
    ProcessingMode,
    ResizeInterpolation,
    iter_ab_prepared_frames,
    run_preprocessing,
)
from cervical_imu_lab.video.transforms import ImageTransform


class _FakeReader:
    def __init__(self, frame_count: int = 4) -> None:
        pts = tuple(100 + value * 3 for value in range(frame_count))
        timestamps = tuple((value - pts[0]) * 0.01 for value in pts)
        self.metadata = VideoMetadata(
            source_path="immutable-source.MOV",
            width_px=12,
            height_px=8,
            frame_count=frame_count,
            duration_s=timestamps[-1] if timestamps else 0.0,
            rotation_deg=0,
            average_rate_hz=100.0 / 3.0,
            time_base_s=0.01,
            start_time_s=1.0,
            source_size_bytes=123,
            source_mtime_ns=456,
            source_sha256="a" * 64,
            codec_name="hevc",
            codec_profile="Main 10",
            pixel_format="yuv420p10le",
            bit_depth=10,
            colour_primaries="bt2020",
            colour_transfer="arib-std-b67-hlg",
            presentation_pts=pts,
            presentation_timestamps_s=timestamps,
        )
        self._frames: list[VideoFrame] = []
        for index, (point, timestamp) in enumerate(zip(pts, timestamps, strict=True)):
            x = np.arange(12, dtype=np.uint8)[None, :]
            y = np.arange(8, dtype=np.uint8)[:, None]
            image = np.empty((8, 12, 3), dtype=np.uint8)
            image[..., 0] = x + index
            image[..., 1] = y * 4
            image[..., 2] = 128
            self._frames.append(VideoFrame(index, point, timestamp, image))

    @property
    def frame_count(self) -> int:
        return len(self._frames)

    def frame(self, index: int) -> VideoFrame:
        return self._frames[index]


def test_mov_is_registered_before_historical_mp4_proxy(tmp_path: Path) -> None:
    video_directory = tmp_path / "measurments" / "video"
    video_directory.mkdir(parents=True)
    original = video_directory / "E1.MOV"
    proxy = video_directory / "E1.mp4"
    original.write_bytes(b"original-main-10-source")
    proxy.write_bytes(b"historical-proxy")
    config = tmp_path / "local app" / "config"
    config.mkdir(parents=True)
    (config / "trials.json").write_text(
        json.dumps(
            {
                "videos": [
                    {
                        "video_id": "E1",
                        "source": {"path": "measurments/video/E1.mp4", "sha256": "legacy"},
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    sources = discover_corpus_sources(tmp_path)

    assert sources["E1"].path == original.resolve()
    assert sources["E1"].source_kind == "original_mov"
    assert sources["E1"].identity.sha256 != sources["E1"].manifest_sha256
    assert sources["E1"].identity.immutable_source is True


def test_real_original_exposes_named_main10_hlg_and_actual_pts() -> None:
    repository = Path(__file__).resolve().parents[2]
    sources = discover_corpus_sources(repository)
    assert {key: value.path.suffix for key, value in sources.items()} == {
        "E1": ".MOV",
        "E2": ".MOV",
        "E3": ".MOV",
    }
    with VideoReader(sources["E1"].path) as reader:
        metadata = reader.metadata
        assert metadata.width_px == 1920
        assert metadata.height_px == 1080
        assert metadata.rotation_deg == 180
        assert metadata.codec_name == "hevc"
        assert metadata.codec_profile == "Main 10"
        assert metadata.bit_depth == 10
        assert metadata.colour_primaries == "bt2020"
        assert metadata.colour_transfer == "arib-std-b67-hlg"
        assert metadata.decode_representation == (
            DecodeRepresentation.UPRIGHT_RGB24_NATIVE_TRANSFER.value
        )
        assert len(metadata.presentation_pts) == reader.frame_count == 3860
        assert tuple(reader.timestamps()) == pytest.approx(metadata.presentation_timestamps_s)
        assert len(metadata.source_sha256) == 64
        reader.assert_source_unchanged()


@pytest.mark.parametrize("rotation", (0, 90, 180, 270))
def test_source_roi_resize_export_coordinate_round_trip(rotation: int) -> None:
    transform = ImageTransform(
        raw_width=20,
        raw_height=12,
        rotation_degrees=rotation,
        crop_xywh=(1, 2, 8, 9),
        resize_wh=(23, 17),
    )
    raw = np.asarray(((3.25, 4.75), (8.0, 2.0), (12.3, 9.1)))
    prepared = transform.raw_to_prepared(raw)
    exported_upright = transform.prepared_to_upright(prepared)
    np.testing.assert_allclose(transform.prepared_to_raw(prepared), raw, atol=1e-12)
    np.testing.assert_allclose(exported_upright, transform.raw_to_upright(raw), atol=1e-12)


def test_resize_uses_explicit_half_pixel_coordinate_convention() -> None:
    transform = ImageTransform(10, 10, crop_xywh=(0, 0, 10, 10), resize_wh=(20, 20))
    np.testing.assert_allclose(transform.crop_to_prepared((0.0, 0.0)), (0.5, 0.5))
    np.testing.assert_allclose(transform.prepared_to_crop((0.5, 0.5)), (0.0, 0.0))


def test_configuration_hash_and_backend_contract_are_explicit() -> None:
    baseline = PreprocessingConfig.preset(PreprocessingProfile.OFF_ORIGINAL)
    duplicate = PreprocessingConfig.preset(PreprocessingProfile.OFF_ORIGINAL)
    cropped = PreprocessingConfig.preset(
        PreprocessingProfile.OFF_ORIGINAL, roi_upright_xywh=(1, 2, 8, 5)
    )
    assert baseline.configuration_sha256 == duplicate.configuration_sha256
    assert baseline.configuration_sha256 != cropped.configuration_sha256
    assert baseline.mode == ProcessingMode.OFFLINE_FULL_SEQUENCE

    classical = PreprocessingConfig.preset(PreprocessingProfile.CLASSICAL_GRAY_CLAHE)
    classical.validate_backend("advanced_klt")
    with pytest.raises(ValueError, match="official RGB input contract"):
        classical.validate_backend("TAPNext++")

    custom = PreprocessingConfig(
        profile=PreprocessingProfile.CUSTOM_DECLARED,
        steps=(PreprocessingStep.create("rgb_to_gray"),),
    )
    assert custom.canonical_payload()["steps"][0]["name"] == "rgb_to_gray"

    recorded = PreprocessingConfig.preset(
        PreprocessingProfile.CLASSICAL_DENOISE_CLAHE,
        roi_upright_xywh=(11, 17, 320, 240),
        output_size_wh=(640, 480),
        interpolation="cubic",
    )
    restored = PreprocessingConfig.from_canonical_payload(recorded.canonical_payload())
    assert restored == recorded
    assert restored.configuration_sha256 == recorded.configuration_sha256


def test_off_baseline_preserves_source_and_missingness_while_crop_resize_is_reversible() -> None:
    reader = _FakeReader()
    source_before = reader.frame(0).image_rgb.copy()
    validity = np.asarray((True, False, True, False))
    config = PreprocessingConfig.preset(
        PreprocessingProfile.OFF_ORIGINAL,
        roi_upright_xywh=(2, 1, 8, 6),
        output_size_wh=(16, 12),
        interpolation=ResizeInterpolation.NEAREST,
    )
    prepared = FramePreprocessor(reader.metadata, config).prepare(
        reader.frame(0), observation_validity=validity
    )

    assert prepared.image.shape == (12, 16, 3)
    assert prepared.preprocessing_profile == "off_original"
    np.testing.assert_array_equal(reader.frame(0).image_rgb, source_before)
    assert reader.frame(0).image_rgb.flags.writeable is True
    np.testing.assert_array_equal(prepared.observation_validity, validity)
    assert prepared.image.flags.writeable is False
    assert prepared.observation_validity is not None
    assert prepared.observation_validity.flags.writeable is False
    point = np.asarray((5.5, 3.25))
    np.testing.assert_allclose(
        prepared.coordinate_transform.prepared_to_upright(
            prepared.coordinate_transform.upright_to_prepared(point)
        ),
        point,
    )


@pytest.mark.parametrize(
    ("profile", "expected_dimensions"),
    (
        (PreprocessingProfile.CLASSICAL_GRAY, 2),
        (PreprocessingProfile.CLASSICAL_GRAY_CLAHE, 2),
        (PreprocessingProfile.CLASSICAL_DENOISE_CLAHE, 2),
        (PreprocessingProfile.CLASSICAL_SCHARR, 2),
        (PreprocessingProfile.CLASSICAL_EDGE_DISTANCE, 2),
        (PreprocessingProfile.EXPERIMENTAL_HLG_TO_SRGB, 3),
    ),
)
def test_backend_specific_presets_are_deterministic(
    profile: PreprocessingProfile, expected_dimensions: int
) -> None:
    reader = _FakeReader()
    config = PreprocessingConfig.preset(profile)
    processor = FramePreprocessor(reader.metadata, config)
    first = processor.prepare(reader.frame(0)).image
    second = processor.prepare(reader.frame(0)).image
    assert first.ndim == expected_dimensions
    np.testing.assert_array_equal(first, second)


def test_offline_run_preserves_frame_count_pts_and_missing_labels_and_reports_cache() -> None:
    reader = _FakeReader()
    validity = {
        index: np.asarray((True, index % 2 == 0, False), dtype=np.bool_)
        for index in range(reader.frame_count)
    }
    cache = PreparedFrameCache(max_bytes=1024 * 1024)
    config = PreprocessingConfig.preset(PreprocessingProfile.CLASSICAL_GRAY)
    first = run_preprocessing(
        reader,  # type: ignore[arg-type]
        config,
        frame_indices=range(reader.frame_count),
        validity_by_frame=validity,
        cache=cache,
        retain_frames=True,
    )
    second = run_preprocessing(
        reader,  # type: ignore[arg-type]
        config,
        frame_indices=range(reader.frame_count),
        validity_by_frame=validity,
        cache=cache,
        retain_frames=True,
    )

    assert first.summary.frame_count == reader.frame_count
    assert first.summary.pts_preserved is True
    assert first.summary.frame_count_preserved is True
    assert first.summary.missing_labels_preserved is True
    assert first.summary.cache_misses == reader.frame_count
    assert second.summary.cache_hits == reader.frame_count
    for index, frame in enumerate(second.retained_frames):
        assert frame.source_pts == reader.metadata.presentation_pts[index]
        np.testing.assert_array_equal(frame.observation_validity, validity[index])


def test_ab_inputs_share_source_observations_but_keep_distinct_configs() -> None:
    reader = _FakeReader(2)
    validity = {0: np.asarray((True, False)), 1: np.asarray((False, True))}
    baseline = PreprocessingConfig.preset(PreprocessingProfile.OFF_ORIGINAL)
    gray = PreprocessingConfig.preset(PreprocessingProfile.CLASSICAL_GRAY)
    pairs = tuple(
        iter_ab_prepared_frames(
            reader,  # type: ignore[arg-type]
            baseline,
            gray,
            frame_indices=(0, 1),
            validity_by_frame=validity,
        )
    )
    assert len(pairs) == 2
    for index, (a, b) in enumerate(pairs):
        assert (a.source_index, a.source_pts, a.timestamp_s) == (
            b.source_index,
            b.source_pts,
            b.timestamp_s,
        )
        assert a.configuration_sha256 != b.configuration_sha256
        np.testing.assert_array_equal(a.observation_validity, validity[index])
        np.testing.assert_array_equal(b.observation_validity, validity[index])
