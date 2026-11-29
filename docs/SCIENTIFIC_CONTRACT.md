# Scientific and measurement contract

## Purpose

The application estimates the **external sensor-centre curve relative to the
lowest available sensor (S8/C7)** during sagittal flexion and extension. The
permanent evidence corpus is the 22 exported CSV trials, the millimetre
coordinate workbook and the three continuous sagittal videos in the parent
repository.

The implementation must extract the maximum defensible information from this
corpus while preserving the distinction between direct measurements, model
outputs and hypotheses. No future independent measurement campaign is assumed.

## Evidence classes

### Direct measurement

- Delsys-exported accelerometer values in `g` and gyroscope values in `deg/s`.
- Delsys-exported EMG values in volts on their own native time coordinate.
- Per-channel timestamps, declared sample counts and sampling-rate metadata.
- S1-S8 initial X/Y coordinates, confirmed by the investigator as millimetres.
- Video pixels and presentation timestamps from a fixed lateral camera.
- Investigator-confirmed attachment: eight sensors glued in dedicated holders
  and retained for the measurement session.
- Investigator-entered holder dimensions, sensing-centre offsets and nominal
  initial holder pitch only after their physical values are supplied explicitly;
  the application must never manufacture missing dimensions.
- Manually digitized visible upper and lower rear-edge endpoints for each
  explicitly identified holder, including their observation frame and source.

### Derived evidence

- Validity masks generated from declared channel sample counts.
- Direction and movement count assigned by visible sagittal motion.
- Video head-angle proxy or manually registered 2D landmark positions.
- Rear-edge orientation, holder-referenced physical scale, rigid-body-derived
  sensing centres and their S8-relative physiological trajectories.
- Retrospective video/IMU time registration, synchronization residuals, tracked
  visibility/confidence and registered video/IMU disagreement.
- Estimated gyro bias, inclination, relative tangent angle, curve coordinates,
  curvature and repeatability metrics.

### Assumptions

- The holder-to-skin relationship is fixed within a trial.
- The selected documented initial-geometry source preserves S1-S8 ordering.
- The one-to-one mapping from recorded channel labels to workbook nodes is an
  explicit analysis hypothesis. It is either label-for-label or end-for-end
  reversed; numerical samples, timestamps and movement direction are never
  reversed by this choice.
- The selected workbook or investigator-derived video holder geometry represents
  a model reference sensor-centre chain; changing source invalidates cached
  estimator results and must be retained in run provenance.
- The visible rear edge and sensing element remain rigidly related inside one
  holder. Distinct holders are not silently assumed mechanically connected.
- A holder-edge-derived millimetre scale is approximately valid within the
  imaged sagittal plane; unknown perspective and out-of-plane tilt remain
  explicit sources of uncertainty.
- The sagittal projection remains adequate when the planarity diagnostic passes.
- The S8/C7 plotted origin is fixed; its unmeasured world translation is not part
  of the output.

### Unresolved quantities

- Exact Delsys sensor/base-station model, selected IMU ranges and firmware.
- Independent confirmation of whether Delsys S1-S8 labels correspond directly
  or in reverse to the workbook S1-S8 holder sequence.
- A hardware time trigger between Delsys and camera.
- Metric video-plane calibration and lens distortion parameters.
- Directly visible physical sensing centres; their image coordinates remain
  inferred from manually identified holder edges and documented rigid offsets.
- Holder-edge pixel localization uncertainty, per-frame visibility, out-of-plane
  motion and video/IMU registration uncertainty until quantified for each run.
- Skin stretch, holder slip, soft-tissue artefact and skin-to-bone transform.
- Vertebral centres or intervertebral motion.

## Coordinate frames

- `S_i`: raw local frame of sensor `i`.
- `W_g`: gravity-aligned estimator frame. Six-axis orientation does not make its
  absolute heading observable.
- `P_native`: calibrated estimator sagittal plane using the workbook's
  downward-positive image-style Y convention.
- `C7_phys`: published physiological sagittal frame. Its origin is the S8/C7
  holder centre, +X is anterior, -X is posterior, +Y is cranial/upward, and -Y
  is caudal/downward.
- `V`: video pixel frame; +x right and +y down unless a calibrated video-plane
  transform explicitly changes it.

The estimator remains in `P_native`. The workbench applies one output-only
translation and reflection to every reported curve:

```text
[x_phys, y_phys]^T = [[1, 0], [0, -1]]
                     ([x_native, y_native]^T - [x_C7, y_C7]^T)
```

S8/C7 must therefore be exactly `(0, 0)` at every reported frame. The initial
curve is neither rotated nor straightened, and no node is forced onto `x=0`.
The UI draws `x=0` and `y=0` only as fixed reference axes.

Signed output tangents use the normal Cartesian convention: angle is measured
from +X and counter-clockwise is positive. Reflecting Y therefore negates
signed tangent change, signed curvature, sagittal angular rate, and signed
external-angle change. An anterior flexion from a near-vertical reference will
usually have a negative signed angle in this convention. This is documented,
not corrected by sign forcing.

Translation and reflection preserve segment lengths, pairwise distances,
Euclidean RMSE, displacement magnitudes, spatial-smoothness magnitudes and
repeatability RMS. They provide no additional measurement information and add
no bending constraint.

Every spatial result and export must declare its frame, axes, angle convention
and units. A 2D curve in `C7_phys` is not world position and not a vertebral
curve.

## Required estimator hierarchy

1. Gyro-only relative orientation diagnostic.
2. Six-axis bias-aware orientation (VQF when available; deterministic
   complementary/SO(3) fallback).
3. Transparent fixed-link/discrete tangent-chain baseline.
4. Robust continuous tangent-angle spline with measured arc length.
5. Optional compact temporal smoother and weak acceleration-consistency term.

No estimator may:

- choose one raw X/Y/Z axis as the whole physical model;
- force monotonic motion;
- cap displacement to appear plausible;
- close an endpoint without a measured endpoint observation;
- infer zero-padding as stationary data;
- choose the sensor assignment solely because its reconstructed curve appears
  more plausible or fits the same data more tightly;
- report a failed solver as a successful fallback without a visible warning.

For video tracking, Enhanced KLT preserves its original comparison behavior
when no later reviewed keyframe is present. Both Enhanced and Advanced KLT may
use explicitly reviewed keyframes for bounded forward/backward fusion;
Advanced KLT may additionally add masked area registration. An automatically
predicted state is never relabelled as a manual observation. ECC acceptance is
algorithmic image evidence, not ground truth.
Invalid visibility gaps remain invalid under forward/backward fusion and under
temporal smoothing. Smoothed endpoints, centres and orientations are a derived
representation stored separately from immutable raw observations; their
difference from raw is a sensitivity diagnostic, not measurement error. Every
reviewed-KLT holder/frame reports its coordinate source (reviewed keyframe,
KLT, optional ECC, directional fusion, or derived smoothing), and a changed
smoothed coordinate is never labelled as a directly observed endpoint.

## Video role

The canonical retained E1/E2/E3 observations are the original HEVC Main-10
MOV files. Source hashes, decoder identity/version, encoded colour metadata,
integer PTS and the named RGB24 decoding boundary are mandatory provenance.
Spatial ROI, temporal interval, preprocessing and tracker-internal crops are
different transformations and cannot be merged silently. All derived tracker
coordinates return to upright source pixels before export. Frame count, PTS
alignment and missing-data masks must remain invariant under preprocessing.

Recorded-video offline analysis is primary. This permits forward/reverse
evidence and whole-sequence diagnostics where the backend supports them, but
does not authorize changing a predictive model's published estimator. Paired
A/B configurations are selected only by held-out manual video evidence under
pre-registered criteria; IMU agreement is prohibited as the selection target.

Neutral is a human-reviewed stationary interval and robust reference estimate.
Analysis start, neutral, movement onset/end and analysis stop are independent
markers. A later neutral crossing/dwell is never accepted automatically, and
cycles are never forced to contain neutral.

The videos may be used at six explicit levels:

1. `context`: playback, posture and attachment visibility.
2. `segmented`: direction and movement windows are assigned.
3. `phase_registered`: a documented time mapping aligns a trial to a video
   segment; this is not independent timing validation when IMU signals informed
   the mapping.
4. `metric_2d_registered`: pixel landmarks are transformed to millimetres using
   a saved plane calibration. Only the registered visible landmarks become a
   position reference.
5. `holder_geometry_referenced_2d`: manually identified visible holder edges
   determine a rigid holder pose and sensing-centre offset; investigator-entered
   physical holder size provides an approximate local scale. This is a
   holder-referenced monocular model output, not a calibrated-camera reference.
6. `cad_diagnostic_planar_2_5d`: the hash-bound tracked holder edge drives a
   real STEP-derived visualization and projected-overlap susceptibility report.
   Image-plane translation, in-plane angle and apparent scale are
   tracker-derived; pitch, yaw and depth are declared assumptions. This level is
   diagnostic only and cannot correct either video or IMU evidence.

Levels 1-3, 5 and 6 are never position ground truth. Levels 5 and 6 must retain the raw
video presentation timestamps, image rotation, user-labelled edge endpoints,
holder geometry profile, camera-facing sign, fixed reference scale, per-frame
visibility, synchronization mapping, source hashes and uncertainty assumptions.
An unidentifiable holder remains missing; tracking cannot manufacture
observations. A holder retained from one directly tracked endpoint must
explicitly disclose that its second endpoint and resulting full-edge pose are
rigid-model inferred. A holder pose retained from spatially distributed patch
features while neither exact endpoint track survives must use the distinct
`patch_consensus_endpoints_inferred` evidence category. Both generated endpoints
remain labelled unobserved, and the exported inlier support must satisfy the
declared robust-consensus gates. Prediction may define a search region but is
never itself an observation.

The main cross-method external-angle statistic must use the same geometric
endpoint-chain estimand from both IMU and video positions. The supplementary
per-holder angle comparison pairs an IMU smoothed local tangent with an
observed holder rear-edge rotation; those physical estimands are distinct and
must remain explicitly labelled as a diagnostic proxy comparison.

When video holder geometry initializes the IMU estimator, baseline agreement
between the same video and the resulting IMU curve is partly imposed. Such a
comparison is statistically dependent and cannot be labelled independent
accuracy or optical validation. The anchored S8/C7 zero and any common
reference-frame zero are coordinate definitions rather than measured errors.

## Permanent-corpus statistical policy

- E1, E2 and E3 are experiment series, not independent participants.
- The unit of repeatability is a trial; time samples are not independent
  replicates.
- Direction branches are analysed separately unless a transformation is shown.
- Endpoint box plots use one direction-normalized endpoint per trial. They show
  flexion, extension and combined descriptive distributions by experiment
  series, with every trial point retained; they never box phase samples.
- Sensor-displacement box plots use one endpoint-to-endpoint resultant distance
  per trial and sensor. Flexion, extension and explicitly labelled combined
  panels retain all eight sensors, and S8/C7 is labelled as zero by frame
  definition rather than measured world immobility.
- Start/end spatial overlays retain two chronological sensor-centre snapshots
  per trial. A geometry-reference-anchored start or end posture may overlap by
  construction and is never interpreted as measured zero error.
- Leave-one-trial-out angle and displacement-vector comparisons are calculated
  only within experiment-series and direction strata. Phase envelopes retain
  dependent phase samples descriptively; RMSE distributions use one scalar per
  trial, and sensor-vector distributions use one scalar per trial and sensor.
- Sensor-by-phase heatmaps retain local tangent change and S8/C7-relative
  phase-displacement fields for each trial. Each cell is the median of
  trial-level absolute or Euclidean LOTO disagreements; cells are descriptive
  dependent phase summaries, not independent replicates. Phase zero and the
  S8/C7 position row are reference-zero by construction.
- ICC is supplementary and deliberately narrow. E1, E2 and E3 are chronological
  recording blocks from the same participant, session and attachment
  configuration; they are not independent participants. The only reported ICC
  is a within-series/direction **spatial-profile ICC(A,1)** (Shrout-Fleiss
  ICC(2,1)): two-way random-effects model, single measurement, absolute
  agreement, with a 95% parametric F interval. Its targets are the seven
  non-anchored locations S7/C6 through S1/C0 and its occasions are repeated
  trials. It is calculated separately for endpoint local-tangent change and
  endpoint displacement magnitude.
- That ICC describes whether one repeated trial preserves the ordered spatial
  profile. It is not participant-level, per-sensor, interday, remount,
  population or accuracy reliability. The sensor targets are spatially
  dependent and fixed, so the confidence interval is assumption-limited; a
  large base-to-tip gradient may also yield a high ICC despite material
  absolute disagreement. Trial-level LOTO disagreement remains primary.
- Global endpoint external-angle ICC and per-sensor participant-level ICC are
  not estimable from the permanent corpus because it contains only one
  independent participant target.
- Current outputs use individual traces, medians, IQR/range, leave-one-out
  deviations, pairwise matrices and sensitivity analyses.
- Population inference and anatomical/clinical accuracy are disabled.
- `difference` or `repeatability deviation` is used without registered reference;
  `error` is reserved for a declared video or synthetic reference quantity.
- Dynamic time warping is exploratory and both warped and unwarped metrics must
  be retained.

## Evidence-tier promotion

- `exploratory`: the run completed but only internal diagnostics are available.
- `synthetic_verified`: numerical and property tests pass against independent
  synthetic truth.
- `corpus_regression_verified`: all 22 trials process deterministically and pass
  import/QC invariants.
- `video_registered`: a documented video phase or metric registration exists;
  the exact video evidence level remains part of the label.

There is intentionally no `anatomically_validated` or `clinically_validated`
tier because this permanent corpus cannot establish those claims.

## Hardware interpretation

The exported rates (approximately 1259.259 Hz EMG and 148.148 Hz IMU) are
compatible with Delsys Trigno Avanti/Snap EMG+ACC+GYRO configuration tables, but
the export does not prove the precise device or selected range. The application
therefore records the hardware as `Delsys, exact model/range unconfirmed` unless
the investigator supplies the missing metadata.

Official vendor references:

- https://www.delsys.com/downloads/USERSGUIDE/trigno/sdk.pdf
- https://delsys.com/downloads/USERSGUIDE/MAN-041-1-2%20Trigno%20Avanti%20Snap%20Biofeedback%20Sensor.pdf
