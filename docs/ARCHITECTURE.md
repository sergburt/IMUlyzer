# Architecture

```text
immutable repository sources
  -> import and explicit validity masks
  -> canonical trial/calibration models
  -> headless estimators and diagnostics
  -> immutable run result and provenance
  -> repeatability/reference statistics
 -> PySide6 views, playback and export
```

## Scientific video/IMU extension

The optional scientific video route adds an independently auditable observation
path. It does not modify retained source videos or promote them to ground truth:

```text
local E1/E2/E3 video and presentation timestamps
 -> upright image/display transform
 -> investigator-labelled lower/upper holder-edge endpoints
 -> documented rigid holder dimensions and sensing-centre offset
 -> selectable tracking branch
    -> local Enhanced KLT or Advanced KLT
       -> identity-bounded holder-oriented feature patches
       -> robust per-holder KLT similarity consensus
       -> optional investigator-reviewed bidirectional keyframe segments
       -> excessive directional disagreement -> explicit missing observation
       -> separately stored raw and gap-preserving temporal representations
       -> Advanced KLT only: optional bounded masked-ECC area registration
       -> explicit endpoint, patch-consensus and missing categories
    -> optional isolated BootsTAPIR, TAPNext++ or CoTracker3-online worker
       -> immutable uint8 RGB frame spool plus the same 16 endpoint queries
       -> optional deterministic ROI and source-coordinate restoration
       -> model point coordinates, visibility/confidence and runtime metadata
       -> explicit initial-annotation, model-prediction and missing categories
 -> holder-edge orientation and geometry-derived sensing centres
 -> fixed holder-referenced millimetre scale
 -> S8-relative physiological coordinates
 -> optional video-backed SensorGeometry provider for the IMU estimator
 -> explicitly registered matched geometric angle/position disagreement
 -> separately labelled holder-edge/model-tangent rotation-proxy disagreement
 -> partial uncertainty and source-identity checks
 -> local session/CSV/NPZ/figure/provenance export
```

The optional STEP diagnostic branches only after immutable tracking evidence:

```text
hash-bound holder tracking + source PTS
 -> reviewed Holder.STEP frame/landmarks/facing registration
 -> real FreeCAD tessellation cache
 -> planar 2.5-D per-holder model transforms
 -> synchronized source-video / 3-D-model review
 -> projected-overlap, sensitivity and model-consistency diagnostics
 -> separate hash-verified model sidecar export
```

This branch has no write-back edge to video tracking, synchronization, IMU
estimation or missingness. Its current transforms contain measured image-plane
components plus explicitly declared pitch/yaw/depth assumptions; viewer-camera
rotation never affects the acquisition-camera overlap calculation.

`video/` modules contain no Qt dependencies. The PySide6 workbench consumes
their immutable observation/model results and runs long tracking computations
off the GUI thread. Existing workbook geometry remains the default estimator
input; selecting video-derived metric geometry is an explicit, traceable
investigator action. Workbook, video-holder and direct external geometry have
different immutable providers and truthful source roles. Provider identity
participates in estimator cache keys; retained footage, investigator mapping
and holder profile are hashed independently.

The tracker registry exposes Enhanced KLT and Advanced KLT as separate local
OpenCV backends. It also implements optional adapters for BootsTAPIR, TAPNext++
and CoTracker3-online. An optional backend becomes selectable only when a
validated runtime manifest exists and every referenced Python executable,
worker, repository and checkpoint is present. SpatialTrackerV2 is represented
by a separate conditional compatibility probe, not an operational tracking
adapter.

With no later reviewed keyframe, Enhanced KLT retains its original streaming
forward/reference-correction path. A later investigator-reviewed keyframe
switches that run to the shared bounded bidirectional processor with ECC forced
off. Advanced KLT uses the same processor with its independently gated ECC
proposal stage. Raw validity is authoritative in both branches; the optional
smoothed representation shares the exact same gaps.

The main application imports neither PyTorch nor any upstream model package.
It writes a temporary memory-mapped RGB spool and versioned JSON request, starts
the backend's isolated Python process, and receives immutable point,
visibility/confidence and metadata arrays. Cancellation or timeout terminates
that child process; malformed, incomplete or failed responses do not enter the
scientific result. The checkpoint SHA-256 is checked before every run; worker
metadata records actual device, Torch/CUDA/GPU identity and peak allocated/
reserved accelerator memory. Holder
identity order, visibility gating, rigid-holder sensing-centre conversion,
metric scale, physiological coordinates, QC and export remain in the common
main-process code rather than being delegated to the model repository.

On Windows, manifests default to
`%LOCALAPPDATA%\CervicalIMULab\runtimes\<backend>\manifest.json`; the explicit
`CERVICAL_IMU_NEURAL_RUNTIME_ROOT` environment variable can override that root.
The project checkout and primary `.venv` contain no neural checkpoint. Neither
`install.ps1`, `run_app.cmd` nor the GUI downloads model repositories or
weights. Runtime creation, license review, checkpoint acquisition and smoke
validation are deliberate external setup actions.

BootsTAPIR uses the official PyTorch TAPIR model path and can run a deterministic
holder-region ROI. TAPNext++ retains recurrent state while feeding one frame at
a time and may append support points without reordering or exporting them as
holder endpoints. CoTracker3 supplies all 16 endpoint identities jointly to the
official online predictor in bounded overlapping windows. Model visibility and
confidence have backend-specific, generally uncalibrated meanings. Only the
initial investigator mapping is a direct annotation; every later learned
coordinate is a model prediction even when automatically reacquired after an
occlusion.

The camera has no independently established intrinsics, lens distortion,
hardware clock synchronization, or depth reference. Consequently this route
produces a **holder-geometry-referenced monocular 2-D sensing-centre proxy**,
not calibrated optical ground truth, vertebral motion, or clinical accuracy.

## Boundaries

- `domain`, `io`, `calibration`, `estimation`, `statistics`, `validation` and
  `persistence` contain no Qt classes.
- `ui` contains widgets and view models but no scientific calculations.
- `services` adapts immutable core results to cancellable generation-ID jobs.
- `cli.py` runs the same core without a GUI.
- Raw repository files are opened read-only and never rewritten.
- Optional model source, runtime and checkpoint files live outside the project
  and primary application environment.

## Recalculation graph

```text
source hash
  -> parse/QC
  -> calibration and orientation
  -> tangent observations
  -> curve reconstruction
  -> trial metrics
  -> multi-trial statistics
  -> figures/export
```

Each committed run stores the complete parameter registry, source hashes,
calibration/manifest hashes, algorithm version, software environment, warnings,
convergence state and evidence tier. Preview calculations are visibly labelled
and never overwrite committed results.

## Responsiveness

- Slider changes are debounced.
- Every compute request has a monotonically increasing generation ID.
- A result is applied only if its generation ID is still current.
- Preview and committed computation are distinct.
- Analysis arrays are never replaced by display-decimated arrays.
- Video decoding and numerical processing do not run on the GUI event thread.
- Learned-model inference runs in a separately cancellable process, not the Qt
  process; TAPNext++ is recurrent per frame and CoTracker3 is window bounded.
