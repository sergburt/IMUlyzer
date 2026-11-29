"""Offline, packaged help for the current desktop workflow (not live session state)."""

from dataclasses import dataclass

from cervical_imu_lab import __version__


@dataclass(frozen=True)
class GuidePage:
    key: str
    title: str
    heading: str
    body: str


# HTML is deliberately limited to QTextDocument's supported subset. In particular,
# the flowchart is selectable text in tables, not a network image or web script.
OVERVIEW_FLOWCHART = """
<h2>Workflow at a glance</h2>
<table width="100%" cellspacing="8" cellpadding="12">
<tr><td colspan="2" bgcolor="#e8f2f8" align="center"><b>1 · Sessions</b><br>
Open your reference session → preserve it → duplicate for a rerun</td></tr>
<tr><td align="center">↓ View retained results</td><td align="center">↓ Rerun from inputs</td></tr>
<tr><td bgcolor="#edf7f3" valign="top"><b>Saved-results path</b><br><br>
Select the original committed RUN<br>↓<br>
Inspect saved Processing / Video / 3D results<br>↓<br>
Open Methods under each study's original parent RUN<br>↓<br>
Open saved Analysis artwork or generate from retained results</td>
<td bgcolor="#edf7f3" valign="top"><b>Recalculation path</b><br><br>
<b>2 · Data:</b> trial inclusion, QC and calibration<br>↓<br>
<b>3 · Video:</b> source, holder geometry, edge mapping, tracking and timing<br>↓<br>
<b>4 · Processing:</b> choose frozen inputs → Preview → Commit full run<br>↓<br>
<b>5 · Methods:</b> parameter grid and timing sweep for that saved RUN<br><br>
<b>Parallel branch from Video → 3D:</b> CAD registration → build → interference review</td></tr>
<tr><td colspan="2" align="center">↓</td></tr>
<tr><td colspan="2" bgcolor="#e8f2f8" align="center"><b>6 · Analysis and export</b><br>
Choose cohort and exact sources → generate figures → export figures and data</td></tr>
<tr><td colspan="2" align="center">↓</td></tr>
<tr><td colspan="2" bgcolor="#edf7f3" align="center"><b>7 · Preserve and verify</b><br>
Save session → export numerical evidence and session → reopen and check</td></tr>
</table>
<p>For IMU-only processing, Video and 3D are optional. Video is needed for
video comparisons or video-derived geometry; 3D is needed for CAD/interference
diagnostics. The planar 3D model is not an input to IMU orientation estimation.</p>
"""

PAGES = (
    GuidePage("overview", "Overview", "IMUlyzer User’s Guide", """
<p>IMUlyzer brings together IMU processing, video holder tracking, a planar CAD
model, sensitivity studies and figure/data export. This guide explains how to
open saved results, repeat a calculation, and test different parameters without
losing your reference results.</p>
<p><b>Publisher:</b> Sergejs Burtovojs. Open <b>Help → About IMUlyzer…</b> for
the application version, copyright, third-party licenses and source information.
Third-party components retain their own license terms and copyright holders.</p>
<p>Extract the portable to a writable folder and start IMUlyzer.exe. Open Public revision 1 in Sessions to inspect the saved study. Duplicate it before experimenting. The ten approved TIFFs are in results/Article/. The E1–E3 sources for saved and fresh workspaces are the three MOVs in measurments/video/Public/.</p>
<p>Apache-2.0 covers project-owned code and original documentation. Third-party software and checkpoints have their own terms. Public is the session name. Check permission before sharing participant videos, IMU data, derived results, CAD or artwork. Exported sessions may contain photographs and historical local paths. <a href="help:licenses">Software licenses and study permissions</a> · <a href="help:sources">Library sources</a></p>
<p>To recover the original, import study/Public-reference.imusession.zip. Import creates a new session ID with the same display name. Select the imported entry, rename it and open it. On restart the portable launcher selects its own Sessions Library again.</p>
<p>Eight neural configurations are included. Seven use CUDA and TAPIR Online uses CPU. TAPNext++ has two checkpoint resolutions. Enhanced KLT, Advanced KLT and Offline Multipass KLT/ECC use OpenCV without a checkpoint. Opening without the bundled runtime disables the bundled neural workers for that launch. Run IMUlyzer.exe --review-terms to see the choices again.</p>
<h2>Choose your starting point</h2>
<ul><li><b>View the same saved results:</b> open the reference session and select
its exact saved RUNs and revisions. No tracking or processing rerun is needed.</li>
<li><b>Repeat the same calculation:</b> duplicate the session, match the original
inputs and settings, then calculate explicitly. Keep the original for comparison.</li>
<li><b>Try different parameters or inputs:</b> work in a named copy, record what
you change, calculate a new result, and compare it with the reference.</li></ul>
""" + OVERVIEW_FLOWCHART + """
<h2>Four concepts to keep separate</h2>
<table width="100%" cellspacing="0" cellpadding="9" border="1">
<tr><th>Item</th><th>What it means</th></tr>
<tr><td>Session</td><td>Settings, retained results, reviews and saved artwork,
organized into revisions.</td></tr>
<tr><td>Preview</td><td>A quick active-trial calculation. It is not a committed multi-trial RUN.</td></tr>
<tr><td>Committed RUN</td><td>Frozen processing inputs and outputs for the included trials.</td></tr>
<tr><td>Tracking / Methods / 3D result</td><td>A separately identified result tied to its exact source;
selecting a different source does not relabel or recalculate it.</td></tr></table>
<h2>View the same saved results</h2>
<ol><li>In <b>Sessions</b>, select the reference session and <b>Open</b> it
(or <b>Import…</b> its exported archive first).</li>
<li>Select the desired committed RUN in the top bar. Check its trial list,
estimator, settings and source identities; the latest RUN is not necessarily your reference.</li>
<li>Select the matching Video tracking revision and, if required, the compatible
3D sidecar. In Methods select the retained execution and check <b>Run details</b>
for its original parent RUN.</li>
<li>Open saved Analysis figures. Use their source specifications to confirm the
RUN, cohort and Methods execution. A saved figure can be viewed without rerunning
its calculation.</li></ol>
<h2>Repeat the same calculation</h2>
<ol><li>Record the reference app version, input file identities, session revision,
RUN, tracking revision and any Methods/3D result being reproduced. Use the same
compatible dependencies and checkpoint when reproducing neural tracking.</li>
<li>In Sessions click <b>Duplicate…</b>, select the new copy, <b>Rename…</b> it,
then <b>Open</b> it. Do not assume duplication switches the active session.</li>
<li>Restore or verify all trial inclusions, calibration choices, sensor order,
geometry, tracking, timing, estimators and reconstruction settings. Saved result
provenance is the reference, not today's defaults or a screenshot.</li>
<li>For an IMU-processing rerun, keep the original tracking revision selected.
Retrack only when you intend to repeat the tracker too; that adds another source
of variation. Follow <a href="guide:processing">Processing</a>:
<b>Preview</b> → inspect → <b>Commit full run</b> → <b>Save session</b>.</li>
<li>Select the new RUN explicitly. Repeat the required
<a href="guide:methods">Methods</a> studies with the same grids and cohort;
build <a href="guide:model3d">3D</a> separately only if needed. Generate figures
from the intended new results in <a href="guide:analysis">Analysis</a>.</li>
<li>Compare numerical values, missing-data masks, trial/frame coverage and
settings—not just curve appearance. Save/export and reopen the new results.</li></ol>
<p>A new result ID or timestamp is expected. Different hardware or dependencies
can change floating-point or neural results; matching setup does not guarantee
bitwise-identical output. Record discrepancies rather than treating a similar
picture as proof of reproduction.</p>
<h2>Try different parameters</h2>
<ol><li>Duplicate, rename and open a working copy. Write down the reference RUN
and the parameter's old value, new value and units.</li>
<li>Turn off <b>Live preview</b> while editing multiple controls. For a controlled
comparison, change one parameter and keep trial inclusion, calibration, sensor
order, geometry, tracking and timing fixed. For example, vary spatial smoothing λ
while keeping τAcc and Huber unchanged.</li>
<li><b>Preview</b> an active trial and inspect it, then <b>Commit full run</b>
for the intended Data-included trials. Save and note the new RUN. For a grid of
values, use <b>Methods → Parameter sensitivity</b> instead.</li>
<li>Use <b>Compare saved runs</b> in Methods and the exported numerical results
to compare reference and variant on matching trials and valid time support.
Check coverage and warnings as well as the reported difference. Lower error or
a smoother curve alone does not establish a better measurement.</li></ol>
<h2>Use different input data</h2>
<p>This build uses a configured measurement corpus: 22 unique trials
(E1_1–E1_7, E2_1–E2_7, E3_1–E3_8), eight sensors S1–S8, geometry in millimetres,
and S8 as the base. It is not an arbitrary CSV-import wizard. A different corpus
needs a compatible trial manifest, CSV/workbook identities and geometry prepared
before it can be processed. Confirm this configuration before loading a new dataset.</p>
<p>A relocated unchanged input can be relinked. An edited, recompressed or
anonymized video has a new identity: link it as a new source, review its mappings
and timing, and create new tracking and dependent results. Do not force it to
inherit an old hash. Keep the old session and files as the reference.</p>
<h2>What must be recalculated after an edit?</h2>
<table width="100%" cellspacing="0" cellpadding="9" border="1">
<tr><th>What changed</th><th>Explicit next step</th></tr>
<tr><td>Data inclusion, calibration or Processing parameters/geometry/timing</td>
<td>Preview, then Commit full run; select the new RUN for downstream work.</td></tr>
<tr><td>Video mapping, corrections or tracking settings</td><td>Review and retrack;
select the new revision in each consumer, then reprocess/rebuild where needed.</td></tr>
<tr><td>3D CAD registration or its tracking revision</td><td>Confirm alignment
and build a new compatible sidecar.</td></tr>
<tr><td>Methods grid, trials or parent RUN</td><td>Check setup and run a new
comparison, or calculate a new timing sweep.</td></tr>
<tr><td>Analysis cohort, tracking comparison or figure style</td><td>Apply the
selection and generate/re-generate figures; this does not rerun Processing or Methods.</td></tr>
</table>
<p>Editing setup never rewrites a saved result. If a plot still shows the old
calculation, check its selected result identity before interpreting it as a
response to your edit.</p>
<p><b>Scientific limit:</b> the reconstruction describes an external sensor-centre chain,
not vertebral motion or a clinically validated anatomical curve. Monocular video
is not independent 3D ground truth. Missing observations must remain missing.</p>
<p>Start with <a href="guide:sessions">Sessions</a>. Help is read-only:
opening it does not change your session, start processing or download anything.</p>
"""),
    GuidePage("sessions", "Sessions", "Start, save and resume", """
<h2>Open a session</h2>
<ol><li>Start your installed application using its supplied launcher.
For the source installation, follow its README and use <b>run_app.cmd</b>.
If you receive a portable distribution, extract it to a writable local folder,
keep its supplied folders together and follow that package's launch/runtime
instructions. For reproduction, use the app and dataset versions recorded with
your reference. The Windows full portable includes its own tracking workers.</li>
<li>Keep the original measurement CSVs, <b>initial_coordinates.xlsx</b>, trial
configuration, videos and CAD assets available. Neural tracking also needs its
compatible environment and model checkpoint. Viewing saved results does not
require rerunning the tracker.</li>
<li>In <b>Sessions → Overview</b>, select your reference session and click
<b>Open</b>. Check its name, saved revision and available results before editing.</li>
<li>For an imported session archive, use <b>Import…</b>. Check the session library
path shown at the bottom. <b>Change library folder…</b> selects another library;
it does not move the current sessions.</li>
<li>Click <b>Duplicate…</b> before experimenting. This saves the active session
and creates a latest-snapshot copy named <b>original name — copy</b>.
Select that copy, use <b>Rename…</b> to give it a clear experiment name, then
<b>Open</b> it. The duplicate is not automatically opened.
Do not use <b>Save as template…</b> when you need retained results: templates
copy setup rather than completed scientific evidence.</li></ol>
<h2>Save at meaningful checkpoints</h2>
<p><b>Save session</b> / <b>Ctrl+S</b> preserves the session without approving its
workflow steps. <b>Save &amp; mark complete</b> additionally checks review prerequisites;
it is not a certificate of scientific accuracy. <b>Next</b> navigates, not calculates.</p>
<p>Confirm that the status says all changes are saved. In Sessions,
<b>Export…</b> writes the latest saved revision and its retained results, not the
entire revision history. Choose a destination outside the session library and
keep the original input files separately.
Before sharing a ZIP, inspect participant images and historical paths. <a href="help:licenses">Review study permissions.</a> Do not assume a session ZIP embeds all videos, CAD files or model checkpoints.
Reopen and verify the saved session or exported bundle before closing the app
when it holds the only copy of completed results.</p>
<h2>Choose the right kind of save</h2>
<ul><li><b>Main Save session / Sessions Export…:</b> retain saved session state
and results. Use these to resume completed work.</li>
<li><b>Processing Save Session…:</b> all-series Data and Processing setup only,
in <code>.processingsetup.json</code>. It does not contain calculated results.</li>
<li><b>Video Save session…:</b> all-series Video and 3D setup only,
in <code>.videosetup.json</code>. It does not contain tracking or 3D results.</li>
<li><b>Methods Export bundle…:</b> a retained numerical study with its receipt
and source information. Keep the matching inputs and parent RUN as well.</li></ul>
<p>Loading a setup file restores controls, not a completed calculation.
See <a href="guide:processing">Processing setup</a> and
<a href="guide:video">Video/3D setup</a> for the restore steps.</p>
<h2>Recovery</h2>
<p><b>History → Restore revision…</b> restores prior saved work through a new revision.
<b>File → Restore unsaved settings draft</b> recovers settings only; it is not a
backup of unsaved result arrays. Do not close a process holding your only completed
study until its session save or <b>Export bundle…</b> has succeeded.</p>
<p><b>Locate missing files…</b> can reconnect a relocated original video by its exact
content hash. Other inputs must be restored through their owning controls or the
configured input paths. A similar-looking replacement file is not the same source.</p>
<p><b>Checkpoint:</b> the correct session opens, original inputs are available,
and the untouched reference session remains saved.</p>
"""),
    GuidePage("data", "Data", "Review trials and calibration", """
<ol><li>Open <b>Data</b>. Check the configured 22 recordings:
<b>E1_1–E1_7</b>, <b>E2_1–E2_7</b> and <b>E3_1–E3_8</b>, each with eight sensor
nodes. E1/E2/E3 identify recording bouts, not independent participants.</li>
<li>Review duration, sampling, node count and QC information. Use the <b>Use</b>
checkboxes to define the trials for the next committed Processing RUN.
<b>Include all</b> and <b>Exclude all</b> affect inclusion, not source data.</li>
<li>Select a trial and inspect its signals. Use a Processing <b>Preview</b> if
diagnostic traces are not yet available. Confirm units, sensor assignment and
the source geometry against the supplied recording records.</li>
<li>For automatic calibration, use automatic mode and request a Processing
<b>Preview</b>; inspect the selected quiet window and validity. Automatic selection
runs during processing, not merely by opening Data. Do not invent a quiet segment
using zero padding or absent samples.</li>
<li>To review manually, open the calibration view in Data, inspect acceleration
norm and angular-rate traces, set <b>Window start (trial-relative)</b> and
<b>Window end (trial-relative)</b> inside the recording, then use
<b>Gravity min / max</b> and <b>Angular rate max</b> to review the validity gates.
Click <b>Use reviewed window</b> and <b>Validate in Processing</b>. This explicitly
requests a Preview; inspect whether the calibration is valid for these inputs.</li>
<li>Use <b>Reject calibration</b> only for an explicit rejection.
<b>Find candidates · unavailable</b> is disabled in this build; it cannot start
a search. Review every selected trial before committing the full dataset.</li></ol>
<h2>Calibration indicators</h2>
<ul><li><b>Blue A:</b> automatic calibration mode; not a manual approval or a guarantee of valid data.</li>
<li><b>Green check:</b> a valid, current manually confirmed calibration.</li>
<li><b>Red cross:</b> explicitly rejected calibration.</li>
<li><b>Amber dash:</b> a pending, invalid or stale manual review; inspect its details.</li></ul>
<p>Changing the reviewed interval, mapping or relevant source can invalidate a
previous acceptance. Saved historical RUNs retain their original evidence.</p>
<h2>Recorded sensor order</h2>
<p><b>Processing → Geometry → Reverse recorded sensor order</b> changes which
complete recorded stream feeds each geometry node. It does not reverse time,
movement direction or the physical coordinate system.</p>
<table width="100%" cellspacing="0" cellpadding="9" border="1">
<tr><th>Setting</th><th>Raw stream → geometry node</th></tr>
<tr><td>Off</td><td>S1→S1/C0, S2→S2/C1, …, S8→S8/C7</td></tr>
<tr><td>On</td><td>S1→S8/C7, S2→S7/C6, …, S8→S1/C0</td></tr></table>
<p>Confirm placement against recording records. When investigating alternatives,
duplicate the session, keep other inputs fixed and save separate committed RUNs.
Their provenance records <code>reverse_sensor_assignment: False</code> for Off
and <code>True</code> for On. A more plausible-looking curve does not establish
the correct assignment.</p>
<p><b>Checkpoint:</b> trial inclusion is intentional, QC warnings are understood,
and calibration supports the selected trials. Do not select a sensor order merely
because it produces a more attractive curve.</p>
"""),
    GuidePage("video", "Video", "Track holders and register timing", """
<h2>Reuse the saved tracking first</h2>
<p>Choose the correct recording series and trial in <b>Video</b>. Load/select the
study's retained tracking result before creating another. A saved Processing RUN
keeps its own frozen tracking reference even if the Video editor selects a newer one.</p>
<h2>To create a new tracking revision</h2>
<ol><li><b>Open video…</b> for the matching E1/E2/E3 recording. Inspect orientation
and playback. Use source presentation timestamps; frame number divided by a nominal
frame rate is not reliable timing for variable-rate recordings.</li>
<li>In <b>Video preparation</b>, review the holder ROI, padding and analysis interval.
Keep the entire intended movement and all holders within the reviewed region.
Review neutral and movement markers where used. ROI selection does not edit the original video.</li>
<li>In <b>Holder geometry</b>, enter the measured rear-edge height, parallel and
perpendicular sensor-centre offsets, edge-facing side and anterior direction.
Confirm dimensions only when independently known. Review the common reference edge
used for scale; do not substitute an assumed holder size.</li>
<li>In <b>Holders edges mapping</b>, choose a clear frame and <b>Use current frame</b>.
Map S1 through S8 in physical order, clicking each lower endpoint then its upper
endpoint: 16 points for eight holders. Review identity, facing and inferred centres.
S1 is cranial; S8 is the base. Do not map invisible edges as if observed.</li>
<li>In <b>Tracking backend</b>, use the backend, checkpoint, preprocessing and
direction/correction settings recorded with your reference result. Different
trackers are alternatives, not interchangeable reproduction settings. For a new
experiment, choose a supported backend with its compatible local environment and
checkpoint for neural tracking. The three OpenCV trackers do not require a checkpoint.</li>
<li>Choose the tracking interval and click <b>Track holder edges</b>. Review
<b>Tracking Analysis</b>: chain overlay, external angle/disagreement, per-sensor
displacement and confidence/visibility. Inspect the whole recording, not just its first frame.</li>
<li>Where correction is supported, pause at a visible reference frame, correct
the actual endpoints and use <b>Add/update reviewed keyframe</b>. Retrack explicitly
to produce a new revision. Manual drafts do not alter a frozen tracking result.</li>
<li>For every IMU trial, use <b>Align</b> and the alignment controls to review its
video segment start and timing. An estimated alignment is a proposal, not hardware
synchronization. Verify the full movement and registration before committing Processing.</li></ol>
<h2>Hand-off to other tabs</h2>
<p><b>Plausibility settings…</b> controls application-side checks for stretched or
collapsed edges, endpoint jumps and abrupt rotation/reversal. New neural runs are
checked automatically. For existing TAPNext++ results, <b>Check saved predictions</b>
creates a separate checked revision without neural inference; the original stays
in the history. Save the session to retain the new revision.</p>
<p>Flagged positions remain visible in yellow with a reason on hover. Use
<b>Previous needing review</b> and <b>Next needing review</b> to visit them.
They are excluded from calculations even if yellow-prediction draft inclusion is
enabled. Review actual endpoints and add a reviewed keyframe, then retrack explicitly.
Manual anchors are preserved. The checks are engineering review triggers, not
proof of accuracy; normal motion or perspective may also need review.</p>
<p>Select the intended frozen <b>Tracking results</b> in Processing and separately
in 3D. Confirm the backend, direction and date. Changed annotations or a newer
Video result do not automatically update either consumer.</p>
<h2>Save or restore all Video and 3D setup</h2>
<ol><li>In Video, use <b>Save session…</b> to write one
<code>.videosetup.json</code> file. It includes the saved setup for all configured
E-series: Video parameters, ROI, geometry, manual annotations and timing setup,
plus each source's 3D CAD registration and view settings.</li>
<li>Use <b>Load session…</b> with the matching sources available. Check the active
source, then open the other saved series to apply and inspect their restored setup.
Open a matching video first if the current one belongs to a different setup.
Exact video identities still have to match; a replacement video is not a relocated copy.</li>
<li>Review the restored controls and any timing-import warning against the trial
and its IMU source before explicitly tracking or building 3D. Restored CAD alignment
must be confirmed before a new build.
The setup file contains no tracking arrays, reconstructed 3D chains, interference
results or Processing RUNs. Use main <b>Save session</b> and Sessions exports to
preserve completed results.</li></ol>
<p><b>Checkpoint:</b> geometry and identities are reviewed; each retained trial has
the intended registration; lost/occluded observations remain marked missing;
the tracking revision and session are saved. A model-predicted endpoint is not
equivalent to a directly observed endpoint.</p>
"""),
    GuidePage("processing", "Processing", "Create a committed multi-trial RUN", """
<ol><li>Confirm Data inclusion first. In <b>Processing</b>, choose an <b>Active trial</b>.
Turn off <b>Live preview</b> while editing several settings if you do not want automatic previews.</li>
<li>Under <b>Compute estimators</b>, choose the branches you need and select the
intended <b>Primary</b>. To reproduce a RUN, match its recorded choices rather
than assuming current defaults. Include <b>Causal VQF</b> if you plan to use
Methods Timing Sensitivity. Additional branches belong to the same RUN;
they do not create additional participants.</li>
<li>Review <b>Orientation</b>, <b>Geometry</b> and <b>Robust curve</b>. Relevant values
include VQF τAcc, spatial tangent smoothing λ and Huber transition. Review sensor
order, initial geometry anchor and reference frame. Advanced settings are always visible.</li>
<li>For the video-derived setup, select <b>Geometry source → Video mapping</b> and
the exact <b>Tracking results</b> revision. Review trial-start coverage and the
workbook-fallback policy. Fallback is not equivalent to video-derived geometry;
inspect which source was actually used per trial. Never enable fallback merely
to hide a failure.</li>
<li>Check video <b>Segment start</b> for each trial and the intended registration.
Click <b>Preview</b> to inspect one trial. Review the sagittal reconstruction,
synchronized traces, calibration and warnings across the movement.</li>
<li>After reviewing representative trials in every bout and direction, click
<b>Commit full run</b>. This processes the Data-included trials, not just the
active preview trial. Wait for completion; inspect failures and coverage.</li>
<li>Save the session and note the new RUN alias and full provenance. Select that
committed RUN explicitly in the top bar before Methods or Analysis. A new RUN
does not transfer an older Methods study to itself.</li></ol>
<h2>Reuse Data and Processing setup</h2>
<p><b>Processing → Setup → Session → Save Session…</b> writes one
<code>.processingsetup.json</code> file for all E-series. It includes Data trial
inclusion and per-trial calibration windows, thresholds and review choices,
plus Processing parameters, estimators, geometry and all trial/video segment
mappings. <b>Load Session…</b> restores both tabs against matching source data.</p>
<p>This is setup only: no calculated results or calibration acceptance evidence
are transferred, and loading does not start calculations. Review the restored
setup, then explicitly Preview or Commit full run. For retained results,
use the main Sessions save/export tools; revision history remains in the session library.</p>
<h2>After changing a parameter</h2>
<p>Changing controls does not rewrite a saved RUN. For a single-parameter test,
keep other settings and input selections fixed, run <b>Preview</b>, then
<b>Commit full run</b> and save. Select the new RUN explicitly for subsequent
Methods/Analysis work. An unchanged tracking revision can be reused; changing
an IMU smoothing parameter does not require retracking the video.</p>
<h2>Interpreting the reconstruction</h2>
<p>Robust spatial and discrete baseline trajectories describe the same external
sensor chain through different reconstructions. S8/C7 is the fixed relative origin;
the sagittal display uses anterior +X and cranial +Y. World translation, skin slip
and vertebral positions are not recovered by making the curve smoother.</p>
<p><b>Checkpoint:</b> a committed RUN contains the planned trials and estimators,
with the intended calibration, geometry, tracking and timing—not merely a preview.</p>
"""),
    GuidePage("model3d", "3D", "Align CAD and inspect interferences", """
<ol><li>In <b>3D</b>, choose the exact <b>Tracking results</b> revision. To inspect
retained results, load the compatible saved model sidecar rather than rebuilding it.</li>
<li>Expand <b>Setup</b> and use <b>Add holder CAD…</b> or <b>Load model sidecar…</b>.
Verify the actual model and dimensions. STEP import needs the supported local CAD
conversion tools; a schematic substitute cannot reproduce a mesh-based result.</li>
<li>Choose the intended <b>Projection plane</b> (XY, XZ or YZ) and check the preview,
not just the selector label. Under <b>Two vertices</b>, select the CAD endpoints
corresponding to video lower → upper. <b>Reverse</b> changes their order.</li>
<li>Use <b>Set CAD sensor centre…</b> to review the physical sensing-centre landmark
in CAD coordinates. Determine all three coordinates using the supported projections
or coordinate entry; a single projection cannot establish hidden depth.</li>
<li>Review <b>3D models per sensor…</b>, <b>Model snapping point</b>,
<b>Forward/back offset</b> and <b>Rotation (+ clockwise)</b> against the retained
setup. Centers anchors the CAD sensing centre; Edges anchors the mapped edge midpoint.
Offsets/rotation are explicit modelling choices, not measurements of out-of-plane motion.</li>
<li>Review <b>Interference scale…</b> and <b>Show model contour</b>. Confirm alignment
on the video, then use <b>Confirm alignment and build</b>. Changed registration or
tracking requires a new build; it does not revise an older sidecar.</li>
<li>Replay synchronized video/model frames. <b>XY / XZ / YZ</b>, <b>Iso</b>,
<b>Flip</b>, <b>Fit</b> and <b>View options</b> change the display camera, not calibration.</li>
<li>Expand <b>Interferences analysis</b>. Inspect event frames, timeline, heatmap
and missing-data states. Save the session and use the available sidecar/analysis
exports to preserve the mesh, source identities, settings and numerical diagnostics.</li></ol>
<p><b>Incremental rebuild:</b> after editing tracking, use <b>Confirm alignment and build</b>
again. When a compatible previous sidecar is available, the app verifies it and reuses
unchanged holder poses and overlap frames; changed or new frames are recalculated.
Progress and the completion message show reused/recalculated overlap-frame counts.
Events and summaries are always regenerated for the current interval. Changes to shared
geometry, scale, assignments or diagnostic settings invalidate dependent calculations.
Older sidecars without reuse metadata, or unavailable/incompatible caches, require a
full build. This does not rerun neural tracking or fill missing points. Save the new
session/result as usual.</p>
<p>The timeline's vertical playhead follows the current video frame during
playback and seeking. It indicates position, not a valid observation at every
frame. <b>Previous correction</b> and <b>Next correction</b> pause playback and
jump to the nearest earlier/later sampled frame with any holder pair outside the
clear (normally green) band, including grey unavailable/model-only observations.
They use the current <b>Interference scale</b>; changing its thresholds immediately
updates the targets. Each click moves to the next qualifying frame, including
consecutive frames, without wrapping. A compatible sidecar for the selected
tracking revision is required. These are review candidates, not confirmed tracking
errors; the buttons do not edit or accept points. Pending manual corrections remain
targets until the saved tracking/sidecar evidence changes.</p>
<p>To transfer setup without results, use the shared
<a href="guide:video">Video Save session…</a> file. CAD alignment changes require
a new 3D build, not a new IMU RUN unless its own inputs also changed.</p>
<p><b>Checkpoint:</b> the saved sidecar identifies the intended tracking revision,
projection, CAD edge and centre, with reviewed contours and explicit assumptions.</p>
<p><b>Limit:</b> this is a planar video-driven model, not measured 3D motion.
Projected overlap is not proof of physical collision. Missing tracking must not be
turned into a continuing model trajectory.</p>
"""),
    GuidePage("methods", "Methods", "Parameter and timing sensitivity", """
<h2>First select the correct parent RUN</h2>
<p>Use the committed RUN in the top bar. The parameter-study selector lists matching
executions first, followed by studies from other parent RUNs. Labels use
<b>RUN-YYYYMMDD-N-S</b>: the original parent RUN followed by the retained study number.
Historical status and exact source identities are available in the tooltip and
<b>Run details</b>. Select an older study explicitly to inspect or export it without
changing the top-bar RUN. It does not complete Methods review for that RUN.
Do not rename an old study's
source to make it appear current. <b>Parameter sensitivity currently has no visible
estimator selector</b>; its binding and recorded manifest determine the branch.
Verify that branch in <b>Run details</b> rather than assuming that changing
Processing's Primary selector changes an existing study.</p>
<h2>Parameter sensitivity</h2>
<ol><li>Open <b>Parameter sensitivity</b>. Show setup if collapsed. Choose the
shared cohort or an explicit trial selection and verify every intended trial.
Keep <b>Processing RUN configuration</b> as the comparison reference for the study.</li>
<li>In <b>Variants</b>, enter comma-separated values for each parameter. To test
one parameter, enter several values for it and one reference value for each
other parameter. To reproduce a saved study, copy its exact grid and cohort.</li>
<li>For example, τAcc = <b>1.5, 3, 6 s</b>, spatial λ = <b>0, 0.2, 0.5</b>
and Huber = <b>1.5, 3, 6°</b> give 27 grid cells plus a nominal baseline per trial:
with 22 trials, <b>616 attempts</b>. This is an example, not a required grid;
the count depends on the selected trials and applicable parameters. The baseline
uses the parent RUN's saved parameters. Missing or failed attempts are not zero-valued results.</li>
<li>Click <b>Check setup</b>, resolve missing source or frozen-calibration/geometry
requirements, then <b>Run offline comparison</b>. No study runs merely by opening the tab.</li>
<li>Inspect <b>Plots</b>, <b>Metrics</b> and <b>Run details</b>. Joint effects and
single-parameter slices use the same saved grid. Use <b>Render</b> after selecting
the desired view/held values. At λ = 0, Huber weighting is inactive.</li>
<li>Save the session and use <b>Export bundle…</b> for a portable numerical study.
Keep the exact execution receipt, trial coverage and warnings with the figures.</li></ol>
<h2>Timing Sensitivity</h2>
<ol><li>Select the intended committed RUN in the top bar. Timing Sensitivity uses
its <b>Causal VQF</b> branch; there is no separate RUN/estimator selection row.
A RUN without this branch is unavailable rather than silently substituted.</li>
<li>Set <b>± range</b> and <b>Step</b> in milliseconds. For a ±1000 ms sweep in
100 ms steps, enter 1000 and 100, giving 21 offsets including zero. Use the retained
study's actual values when reproducing it.</li>
<li>Choose trials from the checkbox dropdown; all trials in the RUN are selected
by default. An empty selection cannot calculate. Click <b>Calculate timing sensitivity</b>.</li>
<li>The IMU reconstruction, calibration, geometry and scale stay fixed. Positive
offsets sample video later: video time = saved mapped time + offset. This tests
timing sensitivity; it does not estimate a recommended correction or rerun Processing.</li>
<li>Inspect <b>Run results → Expand</b> for trial status and common coverage.
The curves use common support across offsets. Median/IQR describe trial spread,
not confidence intervals. Fixed S8 is excluded from the position-error summary.</li>
<li>Saved sweeps have parent-based labels such as <b>RUN-20260927-3-1</b> and
<b>RUN-20260927-3-2</b>. The final suffix is the local sweep number, not a new
Processing RUN. Hover for the exact source. Save and use <b>Export figure and data…</b>.</li></ol>
<h2>Compare a baseline with your changed RUN</h2>
<p>In <b>Compare saved runs</b>, select the retained baseline and new numerical
RUNs. Verify their trials, estimators, units, calibration, geometry, tracking and
timing before attributing a difference to your chosen parameter. Compare numerical
outputs together with validity masks, coverage and warnings; fewer valid samples
can change a summary. When several inputs differ, it is a confounded historical
comparison—not a controlled parameter sweep.</p>
"""),
    GuidePage("analysis", "Analysis", "Inspect, generate and export figures", """
<ol><li>Select the intended committed RUN in the top bar. Expand
<b>Analysis cohort and visible traces</b>. Verify the included cohort, visible traces,
video tracking source and figure style, then click <b>Apply cohort / visibility</b>.
Visible traces must belong to the cohort. Hiding a curve is not the same as
excluding its trial from the statistical cohort.
Alternative per-series <b>Video tracking results</b> affect Analysis only;
the committed RUN's timing and IMU geometry stay fixed.</li>
<li>Browse <b>Trajectories</b>, <b>Distributions</b>, <b>Repeatability</b>,
<b>Geometry</b> and <b>Supplementary</b>. Select the required figure. Saved artwork
may open without loading its numerical arrays or recomputing the study.</li>
<li>Use <b>Generate selected</b> for one figure, <b>Generate all</b> for enabled
figures across the tabs, or <b>Re-generate all</b> to rebuild enabled artwork even
when a cached version exists. Figure generation does not rerun Processing or Methods.</li>
<li>Choose a style profile or custom figure settings in the expanded controls,
then regenerate the affected figures. Match the saved style only if you want the
same appearance. Styling does not change the underlying numerical results.
Check exported dimensions, resolution and text size for your intended use.</li>
<li>Check labels, units, trial coverage, colours, panel layout and missing values.
<b>Dashed connections</b> affects figures with paired connections; it has no effect
on plots without them.</li>
<li><b>Export selected figure…</b> copies the generated standard figure and its
source-bound export files. <b>Export all</b> exports available generated figures
and their export layout; inspect its report/manifest for skipped or missing parts.</li></ol>
<h2>Interactive view versus standard artwork</h2>
<p><b>Enable interactive view</b> opens the selected figure's data for zoom, pan
and curve visibility without rerunning the study. Use the plot-controls option in
<b>View</b> to show navigation tools/checklists, including Timing Sensitivity.</p>
<p><b>Export current view…</b> is available when an interactive view is ready. It
exports that exploratory view, including supported view changes, separately from
the standard saved artwork. Keep the two exports clearly named when comparing them.
Both controls are available in Supplementary too.</p>
<h2>Read distributions and repeatability</h2>
<p>To regenerate the manuscript set, use the main Analysis tab, select the intended committed RUN, show the complete chosen cohort and generate its source plots at 180 mm (Style 3). Choose Export all. Figure 2 uses supplied workflow artwork. Figures 3–10 use the selected sources. Figure 1 is supplied separately. Figure 10 requires the 27 native parameter trajectories and their receipt for this exact RUN. Check Article/manifest.json for skipped figures and use View manuscript figures… for the assembled PDF when available. Figure 9 measures start-referenced displacement-vector RMS. The Methods timing display also reports angle and position errors.</p>
<p>One dot is one trial in the movement distribution plots. In Figure 6 the black dots are means with pointwise 95% confidence intervals. In the middle row of Figure 8 each coloured dot represents a layout, the diamond is the median, and the whiskers span the full layout range. <b>Combined · both directions</b> retains both movement
branches; check their direction labels and normalization. E1/E2/E3 identify
recording bouts from the same participant/session. Their distributions and
repeatability describe this recording, not independent participants or population
uncertainty. A median/IQR is not a confidence interval.</p>
<p>S8/C7 defines the fixed relative origin, so its displayed displacement is zero.
This does not establish that C7 stayed still in the room. Sensor displacement
magnitude is non-negative; use exported anterior/cranial components when direction
matters. Trace visibility and zoom do not change the statistical cohort.</p>
<h2>Methods figures and export names</h2>
<p>The <b>Analysis → Supplementary</b> tab's S1–S3 are parameter-study figures;
S4 is timing sensitivity. Generation uses the latest retained parameter study
for S1–S3 and the latest saved timing sweep for S4, with their full original
Methods cohorts. These may differ from the top-bar RUN or currently visible
Analysis traces. Check the generated figure's source specifications before using it.</p>
<p><b>Export naming:</b> in <b>Trajectories</b>, the individual angle blocks
are <b>A3.1–A3.6</b> and chain blocks are <b>A5.1–A5.6</b>. The existing export
folder <b>Article/Supplementary</b> keeps their TIFF names
<b>Figure_S1.tiff … Figure_S12.tiff</b>, not the combined A3/A5 images.</p>
<p><b>Checkpoint:</b> standard exports include the intended source, cohort, style
and complete panel set. Save the session after artwork generation.</p>
"""),
    GuidePage("checks", "Troubleshooting", "When a result is missing or a step is blocked", """
<table width="100%" cellpadding="10" cellspacing="0" border="1">
<tr><th>Symptom</th><th>Check before changing anything</th></tr>
<tr><td>Setup loaded but no new result</td><td>Setup files restore controls only.
Review them, then explicitly Preview/Commit in Processing or track/build in Video/3D.
Open a full saved session instead if you need retained results without recalculation.</td></tr>
<tr><td>Matching video unavailable</td><td>Locate the unchanged source used by the
setup or result. If video content changed, prepare a new source-bound setup and
new tracking; renaming a file does not restore its original content identity.</td></tr>
<tr><td>No parameter study for the current RUN</td><td>Look for an entry
named for the original source, or choose its original parent committed RUN.
Check the retained execution's branch and exact receipt. A study
from another RUN must not be relabelled to make it visible.</td></tr>
<tr><td>Timing calculation unavailable</td><td>Select a committed RUN containing
Causal VQF, choose at least one trial, and inspect missing video registration or
common coverage. Expand Run results to see per-trial reasons.</td></tr>
<tr><td>DTW alignment unavailable</td><td>The DTW adapter is not implemented in
this build. Use the available event-locked linear-phase or absolute-time view,
with its stated timing assumptions. No substitute DTW curve is calculated.</td></tr>
<tr><td>Methods Check setup fails</td><td>Read the missing prerequisite. Verify
parent cohort, source hashes, frozen calibration/axes and geometry. A legacy RUN
without required frozen evidence may need a new Processing run, not a bypass.</td></tr>
<tr><td>Figures missing from an export</td><td>Check enabled figures, selected sources,
retained Methods studies and generated artwork. Read the export manifest's skipped
entries. Old cached artwork may lack TIFF; regenerate the affected figures with
the intended export style.</td></tr>
<tr><td>Interactive/export-view button disabled</td><td>Select a figure with available
numerical data and enable its interactive view. Standard artwork can remain viewable
even when the corresponding interactive source is unavailable.</td></tr>
<tr><td>Tracking starts with missing inputs</td><td>Check source video, measured
dimensions, 16 edge points, frame interval and backend/checkpoint availability.
Do not silently switch backend to claim the same reproduction.</td></tr>
<tr><td>Correction has not changed plots</td><td>A manual draft is not a tracking
revision. Review, retrack, select the new revision, then rebuild/reprocess affected
consumers. Keep the previous results as historical evidence.</td></tr>
<tr><td>3D projection/contour looks wrong</td><td>Check exact sidecar/tracking revision,
projection plane, endpoint order, sensor centre and snapping point. Preserve the
saved setup before remapping; camera orientation and CAD registration are different.</td></tr>
<tr><td>Not loaded / waiting / unverified</td><td>Saved numerical workspaces load on
demand. Opening a tab can load evidence without recalculating. A historical review
mark is not confirmation that today's inputs are available or unchanged.</td></tr>
<tr><td>Save fails or memory is under pressure</td><td>Keep the app open if it holds
the only completed result. Preserve a verified bundle/session export before restarting.
A settings recovery draft alone does not contain new numerical results.</td></tr>
</table>
<h2>Useful controls</h2>
<ul><li><b>F1:</b> this guide. <b>Ctrl+F:</b> search all guide tabs; Enter finds the next match.</li>
<li><b>Expand / Collapse:</b> show or hide a section without recalculation.</li>
<li><b>View:</b> top-bar visibility, interface size and Analysis/Methods plot controls.</li>
<li><b>Help → Open loading logs folder…:</b> diagnostics for slow or failed loading.</li>
<li><b>Sessions → Runs &amp; Results:</b> retained runs and reproducibility exports.</li>
<li><b>Browse saved numerical results…:</b> inspect arrays and missing-data masks.</li></ul>
<p>When reporting a problem, include the app version, session revision, full source
identities, exact error, relevant loading log and steps to reproduce. Remove personal
paths or identifiers before sharing publicly. Do not send participant video unless
its sharing is authorized.</p>
"""),
)


def page_html(page):
    return """<html><head><style>
body { color: #173c50; font-family: 'Segoe UI', sans-serif; font-size: 11pt; }
h1 { color: #123247; font-size: 22pt; margin-bottom: 16px; }
h2 { color: #087f80; font-size: 14pt; margin-top: 22px; }
p, li { margin-bottom: 10px; }
th { background-color: #e8f2f8; }
td { vertical-align: top; }
a { color: #1464b4; }
</style></head><body>""" + (
        f"<p>IMUlyzer {__version__} · User’s Guide</p><h1>{page.heading}</h1>"
        + page.body + "</body></html>"
    )
