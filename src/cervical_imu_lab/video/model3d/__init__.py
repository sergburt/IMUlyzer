"""Reversible STEP-driven 2.5-D/3-D diagnostic sidecars.

Nothing in this package mutates :class:`~cervical_imu_lab.video.models.TrackingResult`
or an IMU result.  The model pose, projected-overlap, and model-consistency
products are separately hash-bound diagnostic evidence.
"""

from .alignment import (
    planar_alignment_matrix,
    projected_mesh_contour_segments,
    projected_mesh_contours,
    projected_mesh_edges,
    projection_rotation,
)
from .assets import (
    AnalyticalHolderSpec,
    CadLandmark,
    CadModelFrame,
    HolderCadAsset,
    HolderMesh,
    TessellationCancelled,
    TessellationRequest,
    build_analytical_holder_mesh,
    holder_mesh_content_sha256,
    ingest_holder_step,
    tessellate_holder_asset,
)
from .calibrated import (
    CadImageLandmarkObservation,
    CalibratedCamera,
    CalibratedMetricPoseEstimate,
    CalibratedPoseEvidenceContext,
    CalibratedPoseGate,
    MetricPoseNotObservable,
    estimate_calibrated_metric_pose,
)
from .overlap import (
    ModelConsistencyState,
    ModelOverlapEvent,
    ModelOverlapReport,
    ModelOverlapTrialSummary,
    OverlapSensitivityConfiguration,
    OverlapStatus,
    OverlapThresholds,
    build_model_overlap_report,
)
from .persistence import (
    load_model_overlap_report_npz,
    load_video_driven_pose_series_npz,
    save_model_overlap_report_npz,
    save_video_driven_pose_series_npz,
    write_model_overlap_csv_bundle,
)
from .poses import (
    CadPoseRegistration,
    Planar25DConfiguration,
    PoseEvidence,
    VideoDrivenModelPoseSeries,
    assert_tracking_revision_binding,
    build_video_driven_pose_series,
    tracking_result_sha256,
    tracking_revision_provenance,
)
from .workflow import (
    Model3DDiagnosticBundle,
    Model3DWorkflowRequest,
    discover_single_holder_step,
    load_model3d_bundle_zip,
    run_model3d_diagnostic_workflow,
    save_model3d_bundle_zip,
)

__all__ = [
    "AnalyticalHolderSpec",
    "CadLandmark",
    "CadImageLandmarkObservation",
    "CadModelFrame",
    "CadPoseRegistration",
    "CalibratedCamera",
    "CalibratedMetricPoseEstimate",
    "CalibratedPoseEvidenceContext",
    "CalibratedPoseGate",
    "HolderCadAsset",
    "HolderMesh",
    "ModelOverlapEvent",
    "ModelOverlapReport",
    "ModelOverlapTrialSummary",
    "ModelConsistencyState",
    "Model3DDiagnosticBundle",
    "Model3DWorkflowRequest",
    "MetricPoseNotObservable",
    "OverlapThresholds",
    "OverlapSensitivityConfiguration",
    "OverlapStatus",
    "Planar25DConfiguration",
    "planar_alignment_matrix",
    "projected_mesh_contours",
    "projected_mesh_contour_segments",
    "projected_mesh_edges",
    "projection_rotation",
    "PoseEvidence",
    "TessellationCancelled",
    "TessellationRequest",
    "VideoDrivenModelPoseSeries",
    "assert_tracking_revision_binding",
    "build_analytical_holder_mesh",
    "holder_mesh_content_sha256",
    "build_model_overlap_report",
    "build_video_driven_pose_series",
    "discover_single_holder_step",
    "estimate_calibrated_metric_pose",
    "ingest_holder_step",
    "load_model_overlap_report_npz",
    "load_model3d_bundle_zip",
    "load_video_driven_pose_series_npz",
    "save_model_overlap_report_npz",
    "run_model3d_diagnostic_workflow",
    "save_model3d_bundle_zip",
    "save_video_driven_pose_series_npz",
    "tessellate_holder_asset",
    "tracking_result_sha256",
    "tracking_revision_provenance",
    "write_model_overlap_csv_bundle",
]
