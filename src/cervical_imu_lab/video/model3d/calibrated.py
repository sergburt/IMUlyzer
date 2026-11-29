"""Fail-closed optional calibrated metric-3D pose diagnostics."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def _readonly(value: Any, *, dtype: Any, ndim: int, label: str) -> NDArray[Any]:
    output = np.asarray(value, dtype=dtype).copy()
    if output.ndim != ndim:
        raise ValueError(f"{label} must have {ndim} dimensions")
    output.setflags(write=False)
    return output


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class MetricPoseNotObservable(ValueError):
    """Raised when calibrated metric 3-D is not identifiable from the evidence."""


@dataclass(frozen=True, slots=True)
class CalibratedPoseEvidenceContext:
    """Hash- and PTS-bound identity for one optional metric-3D estimate."""

    source_video_sha256: str
    cad_asset_sha256: str
    frame_index: int
    presentation_pts: int
    timestamp_s: float

    def __post_init__(self) -> None:
        for attribute, label, value in (
            ("source_video_sha256", "source-video SHA-256", self.source_video_sha256),
            ("cad_asset_sha256", "CAD-asset SHA-256", self.cad_asset_sha256),
        ):
            digest = str(value).strip().lower()
            if len(digest) != 64:
                raise ValueError(f"{label} must contain 64 hexadecimal characters")
            int(digest, 16)
            object.__setattr__(self, attribute, digest)
        if int(self.frame_index) < 0:
            raise ValueError("calibrated pose frame index cannot be negative")
        if not np.isfinite(float(self.timestamp_s)):
            raise ValueError("calibrated pose timestamp must be finite")
        object.__setattr__(self, "frame_index", int(self.frame_index))
        object.__setattr__(self, "presentation_pts", int(self.presentation_pts))
        object.__setattr__(self, "timestamp_s", float(self.timestamp_s))

    @property
    def context_sha256(self) -> str:
        return _canonical_sha256(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_video_sha256": self.source_video_sha256,
            "cad_asset_sha256": self.cad_asset_sha256,
            "frame_index": self.frame_index,
            "presentation_pts": self.presentation_pts,
            "timestamp_s": self.timestamp_s,
        }


@dataclass(frozen=True, slots=True, eq=False)
class CalibratedCamera:
    """A hash-bound acquisition-camera calibration, never a display camera."""

    camera_matrix: FloatArray
    distortion_coefficients: FloatArray
    image_size_px: tuple[int, int]
    calibration_source_sha256: str
    calibration_rms_px: float | None = None
    model: str = "opencv_pinhole"

    def __post_init__(self) -> None:
        matrix = _readonly(self.camera_matrix, dtype=np.float64, ndim=2, label="camera matrix")
        distortion = _readonly(
            self.distortion_coefficients,
            dtype=np.float64,
            ndim=1,
            label="distortion coefficients",
        )
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            raise ValueError("camera matrix must have finite shape (3, 3)")
        if matrix[0, 0] <= 0.0 or matrix[1, 1] <= 0.0 or not np.isclose(matrix[2, 2], 1.0):
            raise ValueError("camera focal lengths must be positive and homogeneous scale must be one")
        if len(distortion) not in {4, 5, 8, 12, 14} or not np.isfinite(distortion).all():
            raise ValueError("OpenCV distortion vector must have 4, 5, 8, 12, or 14 finite values")
        width, height = (int(item) for item in self.image_size_px)
        if width <= 0 or height <= 0:
            raise ValueError("camera image dimensions must be positive")
        digest = self.calibration_source_sha256.strip().lower()
        if len(digest) != 64:
            raise ValueError("calibration source SHA-256 must contain 64 hexadecimal characters")
        int(digest, 16)
        if self.calibration_rms_px is not None and (
            not np.isfinite(self.calibration_rms_px) or self.calibration_rms_px < 0.0
        ):
            raise ValueError("calibration RMS must be a non-negative finite pixel value")
        if self.model != "opencv_pinhole":
            raise ValueError("only the explicitly calibrated OpenCV pinhole model is supported")
        object.__setattr__(self, "camera_matrix", matrix)
        object.__setattr__(self, "distortion_coefficients", distortion)
        object.__setattr__(self, "image_size_px", (width, height))
        object.__setattr__(self, "calibration_source_sha256", digest)

    @property
    def calibration_sha256(self) -> str:
        return _canonical_sha256(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "camera_matrix": self.camera_matrix.tolist(),
            "distortion_coefficients": self.distortion_coefficients.tolist(),
            "image_size_px": list(self.image_size_px),
            "calibration_source_sha256": self.calibration_source_sha256,
            "calibration_rms_px": self.calibration_rms_px,
            "model": self.model,
        }


@dataclass(frozen=True, slots=True)
class CadImageLandmarkObservation:
    """One reviewed CAD-to-acquisition-image correspondence."""

    landmark_name: str
    point_cad_mm: tuple[float, float, float]
    point_image_px: tuple[float, float]
    confidence: float = 1.0
    reviewed: bool = True

    def __post_init__(self) -> None:
        if not self.landmark_name.strip():
            raise ValueError("calibrated landmark name is required")
        point_3d = np.asarray(self.point_cad_mm, dtype=np.float64)
        point_2d = np.asarray(self.point_image_px, dtype=np.float64)
        if point_3d.shape != (3,) or not np.isfinite(point_3d).all():
            raise ValueError("CAD landmark must contain three finite millimetre coordinates")
        if point_2d.shape != (2,) or not np.isfinite(point_2d).all():
            raise ValueError("image landmark must contain two finite pixel coordinates")
        if not np.isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("landmark confidence must be between zero and one")
        object.__setattr__(self, "point_cad_mm", tuple(float(item) for item in point_3d))
        object.__setattr__(self, "point_image_px", tuple(float(item) for item in point_2d))


@dataclass(frozen=True, slots=True)
class CalibratedPoseGate:
    """Predeclared observability and quality limits for optional metric 3-D."""

    minimum_correspondences: int = 6
    require_non_coplanar: bool = True
    maximum_reprojection_rmse_px: float = 3.0
    require_all_positive_depth: bool = True
    minimum_observation_confidence: float = 0.8
    require_points_inside_image: bool = True

    def __post_init__(self) -> None:
        if self.minimum_correspondences < 4:
            raise ValueError("metric PnP requires at least four correspondences")
        if not np.isfinite(self.maximum_reprojection_rmse_px) or self.maximum_reprojection_rmse_px <= 0.0:
            raise ValueError("maximum reprojection RMS must be positive finite pixels")
        if not np.isfinite(self.minimum_observation_confidence) or not (
            0.0 <= self.minimum_observation_confidence <= 1.0
        ):
            raise ValueError("minimum landmark confidence must be within [0, 1]")

    def to_dict(self) -> dict[str, Any]:
        return {
            "minimum_correspondences": self.minimum_correspondences,
            "require_non_coplanar": self.require_non_coplanar,
            "maximum_reprojection_rmse_px": self.maximum_reprojection_rmse_px,
            "require_all_positive_depth": self.require_all_positive_depth,
            "minimum_observation_confidence": self.minimum_observation_confidence,
            "require_points_inside_image": self.require_points_inside_image,
        }


@dataclass(frozen=True, slots=True, eq=False)
class CalibratedMetricPoseEstimate:
    """One diagnostic PnP result that cannot modify video or IMU evidence."""

    model_to_camera_matrix_mm: FloatArray
    rotation_vector_rad: FloatArray
    translation_vector_mm: FloatArray
    reprojection_errors_px: FloatArray
    reprojection_rmse_px: float
    all_positive_depth: bool
    accepted_candidate_count: int
    evaluated_candidate_count: int
    solver: str
    camera_calibration_sha256: str
    correspondence_sha256: str
    evidence_context: CalibratedPoseEvidenceContext
    gate: CalibratedPoseGate
    evidence_role: str = "optional_calibrated_metric_3d_diagnostic_no_write_back"

    def __post_init__(self) -> None:
        matrix = _readonly(
            self.model_to_camera_matrix_mm,
            dtype=np.float64,
            ndim=2,
            label="metric model matrix",
        )
        rvec = _readonly(self.rotation_vector_rad, dtype=np.float64, ndim=1, label="rotation vector")
        tvec = _readonly(
            self.translation_vector_mm,
            dtype=np.float64,
            ndim=1,
            label="translation vector",
        )
        errors = _readonly(
            self.reprojection_errors_px,
            dtype=np.float64,
            ndim=1,
            label="reprojection errors",
        )
        if matrix.shape != (4, 4) or rvec.shape != (3,) or tvec.shape != (3,):
            raise ValueError("calibrated metric pose has invalid matrix/vector dimensions")
        if not np.isfinite(matrix).all() or not np.isfinite(rvec).all() or not np.isfinite(tvec).all():
            raise ValueError("calibrated metric pose must be finite")
        if not len(errors) or not np.isfinite(errors).all() or np.any(errors < 0.0):
            raise ValueError("reprojection errors must be non-negative finite pixels")
        if not np.isfinite(self.reprojection_rmse_px) or self.reprojection_rmse_px < 0.0:
            raise ValueError("reprojection RMS must be a non-negative finite pixel value")
        if self.accepted_candidate_count < 1 or self.evaluated_candidate_count < 1:
            raise ValueError("accepted metric pose must record evaluated and accepted candidates")
        if self.accepted_candidate_count > self.evaluated_candidate_count:
            raise ValueError("accepted PnP candidates cannot exceed evaluated candidates")
        if self.evidence_role != "optional_calibrated_metric_3d_diagnostic_no_write_back":
            raise ValueError("calibrated metric pose must retain its non-correction evidence role")
        object.__setattr__(self, "model_to_camera_matrix_mm", matrix)
        object.__setattr__(self, "rotation_vector_rad", rvec)
        object.__setattr__(self, "translation_vector_mm", tvec)
        object.__setattr__(self, "reprojection_errors_px", errors)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_to_camera_matrix_mm": self.model_to_camera_matrix_mm.tolist(),
            "rotation_vector_rad": self.rotation_vector_rad.tolist(),
            "translation_vector_mm": self.translation_vector_mm.tolist(),
            "reprojection_errors_px": self.reprojection_errors_px.tolist(),
            "reprojection_rmse_px": self.reprojection_rmse_px,
            "all_positive_depth": self.all_positive_depth,
            "accepted_candidate_count": self.accepted_candidate_count,
            "evaluated_candidate_count": self.evaluated_candidate_count,
            "solver": self.solver,
            "camera_calibration_sha256": self.camera_calibration_sha256,
            "correspondence_sha256": self.correspondence_sha256,
            "evidence_context": self.evidence_context.to_dict(),
            "evidence_context_sha256": self.evidence_context.context_sha256,
            "gate": self.gate.to_dict(),
            "evidence_role": self.evidence_role,
        }


def _candidate_key(rvec: FloatArray, tvec: FloatArray) -> tuple[float, ...]:
    return tuple(np.round(np.concatenate((rvec.ravel(), tvec.ravel())), decimals=10).tolist())


def estimate_calibrated_metric_pose(
    camera: CalibratedCamera,
    observations: tuple[CadImageLandmarkObservation, ...],
    *,
    context: CalibratedPoseEvidenceContext,
    gate: CalibratedPoseGate | None = None,
) -> CalibratedMetricPoseEstimate:
    """Estimate a metric pose only when calibrated evidence passes strict gates."""

    gate = CalibratedPoseGate() if gate is None else gate
    observations = tuple(
        item for item in observations if item.confidence >= gate.minimum_observation_confidence
    )
    if len(observations) < gate.minimum_correspondences:
        raise MetricPoseNotObservable(
            f"metric 3-D requires at least {gate.minimum_correspondences} reviewed correspondences; "
            f"received {len(observations)}"
        )
    if not all(item.reviewed for item in observations):
        raise MetricPoseNotObservable("all calibrated metric-3D correspondences must be reviewed")
    names = tuple(item.landmark_name for item in observations)
    if len(names) != len(set(names)):
        raise MetricPoseNotObservable("calibrated metric-3D landmark identities must be unique")
    object_points = np.asarray([item.point_cad_mm for item in observations], dtype=np.float64)
    image_points = np.asarray([item.point_image_px for item in observations], dtype=np.float64)
    if gate.require_points_inside_image:
        width, height = camera.image_size_px
        inside = (
            (image_points[:, 0] >= 0.0)
            & (image_points[:, 0] < width)
            & (image_points[:, 1] >= 0.0)
            & (image_points[:, 1] < height)
        )
        if not np.all(inside):
            raise MetricPoseNotObservable(
                "calibrated metric-3D correspondences must lie inside the acquisition image"
            )
    object_rank = int(np.linalg.matrix_rank(object_points - object_points.mean(axis=0), tol=1e-9))
    image_rank = int(np.linalg.matrix_rank(image_points - image_points.mean(axis=0), tol=1e-9))
    required_object_rank = 3 if gate.require_non_coplanar else 2
    if object_rank < required_object_rank or image_rank < 2:
        qualifier = "non-coplanar" if gate.require_non_coplanar else "non-collinear"
        raise MetricPoseNotObservable(
            f"metric 3-D requires a {qualifier}, nondegenerate CAD/image landmark configuration"
        )

    candidates: dict[tuple[float, ...], tuple[FloatArray, FloatArray, str]] = {}
    solver_flags = (
        ("SQPNP", cv2.SOLVEPNP_SQPNP),
        ("EPNP", cv2.SOLVEPNP_EPNP),
    )
    for solver_name, flag in solver_flags:
        try:
            solved = cv2.solvePnPGeneric(
                object_points,
                image_points,
                camera.camera_matrix,
                camera.distortion_coefficients,
                flags=flag,
            )
        except cv2.error:
            continue
        if not solved or not bool(solved[0]):
            continue
        for raw_rvec, raw_tvec in zip(solved[1], solved[2], strict=True):
            rvec = np.asarray(raw_rvec, dtype=np.float64).reshape(3)
            tvec = np.asarray(raw_tvec, dtype=np.float64).reshape(3)
            candidates.setdefault(_candidate_key(rvec, tvec), (rvec, tvec, solver_name))
    if not candidates:
        raise MetricPoseNotObservable("OpenCV PnP produced no candidate pose")

    accepted: list[tuple[float, FloatArray, FloatArray, FloatArray, bool, str]] = []
    for rvec, tvec, solver_name in candidates.values():
        rotation, _ = cv2.Rodrigues(rvec)
        depths = (rotation @ object_points.T + tvec[:, None])[2]
        all_positive = bool(np.all(depths > 0.0))
        projected, _ = cv2.projectPoints(
            object_points,
            rvec,
            tvec,
            camera.camera_matrix,
            camera.distortion_coefficients,
        )
        errors = np.linalg.norm(projected.reshape(-1, 2) - image_points, axis=1)
        rmse = float(np.sqrt(np.mean(np.square(errors))))
        if gate.require_all_positive_depth and not all_positive:
            continue
        if rmse > gate.maximum_reprojection_rmse_px:
            continue
        accepted.append((rmse, rvec, tvec, errors, all_positive, solver_name))
    if not accepted:
        raise MetricPoseNotObservable(
            "PnP candidates failed positive-depth or preregistered reprojection gates"
        )
    accepted.sort(key=lambda item: (item[0], item[5], _candidate_key(item[1], item[2])))
    rmse, rvec, tvec, errors, all_positive, solver_name = accepted[0]
    rotation, _ = cv2.Rodrigues(rvec)
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = tvec
    correspondence_payload = [
        {
            "landmark_name": item.landmark_name,
            "point_cad_mm": list(item.point_cad_mm),
            "point_image_px": list(item.point_image_px),
            "confidence": item.confidence,
            "reviewed": item.reviewed,
        }
        for item in observations
    ]
    return CalibratedMetricPoseEstimate(
        model_to_camera_matrix_mm=matrix,
        rotation_vector_rad=rvec,
        translation_vector_mm=tvec,
        reprojection_errors_px=errors,
        reprojection_rmse_px=rmse,
        all_positive_depth=all_positive,
        accepted_candidate_count=len(accepted),
        evaluated_candidate_count=len(candidates),
        solver=solver_name,
        camera_calibration_sha256=camera.calibration_sha256,
        correspondence_sha256=_canonical_sha256(correspondence_payload),
        evidence_context=context,
        gate=gate,
    )
