# IMUlyzer 1.0.0 — User’s Guide

Publisher: **Sergejs Burtovojs**.

Open **Help → User’s Guide…** or press **F1** for this guide in the application. **Ctrl+F** searches across its tabs; Enter finds the next match. The guide works offline and does not change your session.

The application tabs are **Sessions, Data, Processing, Video, 3D, Methods and Analysis**. This guide explains how to inspect saved results, repeat a calculation and investigate changes to supported inputs or parameters.

[Overview](#overview) | [Sessions](#sessions) | [Data](#data) | [Video](#video) | [Processing](#processing) | [3D](#model3d) | [Methods](#methods) | [Analysis](#analysis) | [Troubleshooting](#checks)

<a id="overview"></a>

## Overview — Choose what you want to do

IMUlyzer brings together IMU processing, video holder tracking, a planar CAD model, sensitivity comparisons and figure export. Start from a saved reference session whenever possible: its numerical results and source identities provide a baseline for your own work.

**Publisher:** Sergejs Burtovojs. Open **Help → About IMUlyzer…** for the application version, copyright, third-party licenses and source information. Third-party components retain their own license terms and copyright holders.

Extract the portable to a writable folder and start IMUlyzer.exe. Open Public revision 1 in Sessions to inspect the saved study. Duplicate it before experimenting. The ten approved TIFFs are in results/Article/. The E1–E3 sources for saved and fresh workspaces are the three MOVs in measurments/video/Public/.

Apache-2.0 covers project-owned code and original documentation. Third-party software and checkpoints have their own terms. Public is the session name. Check permission before sharing participant videos, IMU data, derived results, CAD or artwork. Exported sessions may contain photographs and historical local paths. See [software scope and permissions](../LICENSE_SCOPE.md). In the portable, open [the offline license center](../licenses/INDEX.html).

To recover the original, import study/Public-reference.imusession.zip. Import creates a new session ID with the same display name. Select the imported entry, rename it and open it. On restart the portable launcher selects its own Sessions Library again.

Eight neural configurations are included. Seven use CUDA and TAPIR Online uses CPU. TAPNext++ has two checkpoint resolutions. Enhanced KLT, Advanced KLT and Offline Multipass KLT/ECC use OpenCV without a checkpoint. Opening without the bundled runtime disables the bundled neural workers for that launch. Run IMUlyzer.exe --review-terms to see the choices again.

### 1 · Inspect saved results

1. In **Sessions**, select the reference session and click **Open**. Select its saved committed RUN in the top bar.
2. Inspect representative Processing trials, the intended Video tracking revision and any compatible 3D sidecar. Select retained Methods executions explicitly and check their original parent RUN in **Run details**.
3. Open saved Analysis artwork or generate figures from retained numerical results. Opening a result does not rerun the tracker or computation. You do not need to recalculate merely to view completed work.

### 2 · Repeat the same calculation

1. Record the reference app version, exact input files and source identities, selected RUN, tracking revision, estimator, trial inclusion, calibration, geometry, timing and parameters. Use the original saved configuration, not today's defaults or values copied from a picture.
2. Save the reference. In Sessions choose **Duplicate…**, select the new copy, **Rename…** it, then **Open** it. Keep the original unchanged.
3. For an IMU-processing rerun, retain the reference tracking revision and timing. Only retrack if you intend to repeat the tracking step too; then match its backend, checkpoint, environment, preprocessing, interval and manual references.
4. Review Data and Processing setup. Use **Preview** to inspect an active trial, then **Commit full run** to calculate the included trials. Save the session and select the new committed RUN explicitly.
5. Repeat Methods calculations only when you need new sensitivity results for this RUN. Build 3D only when you need a new model result from the selected tracking/CAD setup. Generate/export figures from the intended retained results.
6. Compare numerical tables, validity masks, coverage and warnings against the baseline, not just the rendered curves. A new execution identity or timestamp is expected. Different hardware or dependencies can change floating-point or neural results; this guide does not promise bitwise equality or an unverified numerical tolerance.

### 3 · Try different parameters or supported inputs

1. Duplicate, rename and open a working copy as above. Turn off **Live preview** while editing multiple controls.
2. For a controlled comparison, change one variable at a time and record its name, old value, new value and unit. Keep trial inclusion, calibration, geometry, tracking revision and timing unchanged unless one of those is the variable under investigation.
3. Preview, inspect and commit a new RUN. In Methods use **Compare saved runs** to compare the baseline and changed RUN, for settings, source identities and scalar metrics. Inspect trial arrays and validity masks in Sessions → Runs & Results → Browse saved numerical results…. For a systematic grid, use **Parameter sensitivity** instead of manually editing many copies.
4. Recalculate only the affected stages, as summarized below. Keep the baseline and new results separately and save the session after each completed calculation.

Changing several inputs at once is exploratory: it cannot isolate which change caused a difference. Changing the contents of an input creates a new experiment/source identity, not a relocated copy of the old one. Do not bypass a hash mismatch to attach old results or annotations to new data.

### Supported measurement inputs

The current measurement adapter is configured for **22 trials**, **E1_1–E1_7**, **E2_1–E2_7** and **E3_1–E3_8**, with eight sensors **S1–S8**. It verifies the CSVs and coordinate workbook against its trial manifest; workbook geometry uses millimetres and S8 as the base. There is no arbitrary CSV-import wizard. A different corpus requires a compatible, correctly prepared trial configuration and source bindings; merely replacing files in the measurements folder is not enough. You can change the supported setup/parameters in the controls described below without modifying the reference recordings.

### Workflow at a glance

**1 · Sessions**  Open the reference → preserve it → duplicate, rename and open the copy for a rerun

| Saved-results path | Recalculation path |
|---|---|
| **Saved-results path**<br><br> Select the reference committed RUN<br>↓<br> Inspect saved Processing / Video / 3D results<br>↓<br> Select Methods executions by their original parent RUN<br>↓<br> Open saved Analysis artwork or generate from retained results | **Recalculation path**<br><br> **2 · Data:** trial inclusion and calibration<br>↓<br> **3 · Video, if needed:** map, track and register timing<br>↓<br> **4 · Processing:** choose inputs → Preview → Commit full run<br>↓<br> **5 · Methods, if needed:** parameter grid or timing sweep<br><br> **Separate branch from Video → 3D:** CAD registration → build → interference review |

**6 · Analysis and export**  Choose cohort and exact sources → apply selection → generate → export figures/data

**7 · Preserve and verify**  Save session → export numerical evidence and session → reopen and check

Video and 3D are optional for an IMU-only calculation using workbook geometry. Video is required for video comparisons or video-derived geometry; 3D is needed for model-interference diagnostics. The planar 3D model is separate and is not an input to IMU orientation estimation.

### What must be recalculated after an edit?

| What changed | Explicit next step |
| --- | --- |
| Data inclusion, calibration or Processing parameters/geometry/timing | Preview, then Commit full run; select the new RUN for downstream work. |
| Video mapping, manual corrections or tracking settings | Review and explicitly retrack; select the new revision in each consumer, then reprocess/rebuild where needed. |
| 3D CAD registration or the tracking revision used by 3D | Confirm alignment and build a new compatible sidecar. |
| Methods grid, trial selection or parent RUN | Check setup and run a new comparison, or calculate a new timing sweep. |
| Analysis cohort, tracking comparison choice or figure style | Apply the selection and generate/re-generate figures; this does not rerun Processing or Methods. |

Editing setup never rewrites a saved result. If a plot still shows the old calculation, check its selected result identity before interpreting it as a response to your edit.

### Four concepts to keep separate

| Item | What it means |
| --- | --- |
| Session | Settings, retained results, reviews and saved artwork, organized into revisions. |
| Preview | A quick active-trial calculation. It is not a committed multi-trial RUN. |
| Committed RUN | Frozen processing inputs and outputs for the included trials. |
| Tracking / Methods / 3D result | A separately identified result tied to its exact source; selecting a different source does not relabel or recalculate it. |

**Scientific boundary:** the study describes an external sensor-centre chain, not vertebral motion or a clinically validated anatomical curve. Monocular video is not independent 3D ground truth. Missing observations must remain missing.

Start with [Sessions](#sessions). Help is read-only: opening it does not change your session, start processing or download anything.

<a id="sessions-saving-and-resuming-a-complete-experiment"></a>

<a id="sessions"></a>

## Sessions — Start, save and resume

### Open a reference or working session

1. Start your installed application using its supplied launcher. For the source installation, follow its README and use **run_app.cmd**. If you receive a portable package, extract it to a writable local folder, keep its supplied folders together and follow that package's launch/runtime instructions. See the Windows portable instructions in Overview.
2. Keep the original measurement CSVs, **initial_coordinates.xlsx**, trial configuration, videos and CAD assets available. Neural tracking also needs its compatible environment and model checkpoint. Viewing saved results does not require rerunning the tracker.
3. In **Sessions → Overview**, select the reference session and click **Open**. Confirm its name, saved revision and chosen RUN rather than assuming the last-opened session is the reference.
4. For an imported session archive, use **Import…**. Check the session library path shown at the bottom. **Change library folder…** selects another library; it does not move the current sessions.
5. Click **Duplicate…** before experimenting. This saves the active session first and creates a copy of its latest saved snapshot. Select the new `— copy` entry, choose **Rename…** for a clear rerun name, then **Open** it; duplication alone does not switch to the copy. Do not use **Save as template…** when you need retained results: templates copy setup rather than completed numerical evidence.

### Save at meaningful checkpoints

**Save session** / **Ctrl+S** preserves the session without approving its workflow steps. **Save & mark complete** additionally checks review prerequisites; it is not a certificate of scientific accuracy. **Next** navigates, not calculates.

Confirm that the status says all changes are saved. **Sessions → Export…** writes the latest saved revision with its retained results, not the entire revision history. Choose a destination outside the session library and keep original input files separately. Before sharing an export, inspect participant imagery and historical local paths and check [study permissions](../LICENSE_SCOPE.md). Do not assume a session ZIP embeds all videos, CAD files or model checkpoints. **Import…** verifies an exported session and adds it to the library; select it and click Open. Reopen and verify the saved session or exported bundle before closing the app when it holds the only copy of completed results.

### Recovery

**History → Restore revision…** restores prior saved work through a new revision. **File → Restore unsaved settings draft** recovers settings only; it is not a backup of unsaved result arrays. Do not close a process holding your only completed study until its session save or **Export bundle…** has succeeded.

**Locate missing files…** can reconnect a relocated original video by its exact content hash. Other inputs must be restored through their owning controls or the configured input paths. A similar-looking replacement file is not the same source.

### Choose the right kind of save

- **Main Save session / Sessions Export…:** retain saved session state and results. Use these to resume completed work.
- **Processing Save Session…:** all-series Data and Processing setup only, in `.processingsetup.json`; no calculated results.
- **Video Save session…:** all-series Video and 3D setup only, in `.videosetup.json`; no tracking or 3D results.
- **Methods Export bundle…:** a retained numerical study with its receipt and source information. Keep the matching inputs and parent RUN as well.

Loading a setup file restores controls, not a completed calculation. Follow the restore steps in [Processing](#processing) or [Video](#video), then calculate explicitly if you need new results.

**Checkpoint:** the correct session opens, original inputs are available, and the untouched reference session remains saved.

<a id="data"></a>

## Data — Review trials and calibration

1. Open **Data** and check the configured recordings and eight sensor nodes. For the supplied corpus, E1/E2/E3 identify recording bouts, not independent participants. Confirm that the files match the session and supported trial configuration.
2. Review duration, sampling, node count and QC information. Use the **Use** checkboxes to define the trials for the next committed Processing RUN. **Include all** and **Exclude all** affect inclusion, not source data.
3. Select a trial and inspect its signals. Use a Processing **Preview** if diagnostic traces are not yet available. Confirm units, sensor assignment and the source geometry against the supplied recording records.
4. If using automatic calibration, keep the intended automatic mode; quiet-window selection occurs during an explicitly requested Processing calculation. Do not invent a quiet segment using zero padding or absent samples.
5. To review manually, inspect raw acceleration norm and angular-rate traces, set **Window start (trial-relative)** and **Window end (trial-relative)** inside the recording, review **Gravity min / max** and **Angular rate max**, then click **Use reviewed window**. Click **Validate in Processing** to run an explicit Preview for the active trial and inspect its calibration diagnostics. Alternatively, **Commit full run** validates the computed trials together: each reviewed interval receives a green check only when its own calibration succeeds and its source, interval and settings still match. These checks are retained with the saved session and result. Editing an interval or changing its settings requires validation again. Automatic calibration keeps its **A** indicator. A reviewed request alone is not calculated acceptance; a green check confirms the numerical calibration checks, not physical accuracy.
6. Use **Reject calibration** only for an explicit rejection. **Find candidates · unavailable** is disabled: immediate candidate search is not implemented. Review every selected trial before committing the full dataset.

### Calibration indicators

- **Blue A:** automatic calibration mode; not a manual approval or a guarantee of valid data.
- **Green check:** a valid, current manually confirmed calibration.
- **Red cross:** explicitly rejected calibration.
- **Amber dash:** a pending, invalid or stale manual review; inspect its details.

Changing the reviewed interval, mapping or relevant source can invalidate a previous acceptance. Saved historical RUNs retain their original evidence.

### Recorded sensor order

**Processing → Geometry → Reverse recorded sensor order** changes which complete recorded stream feeds each geometry node. It does not reverse time, movement direction or the physical coordinate system.

| Setting | Raw stream → geometry node |
| --- | --- |
| Off | S1→S1/C0, S2→S2/C1, …, S8→S8/C7 |
| On | S1→S8/C7, S2→S7/C6, …, S8→S1/C0 |

Confirm placement against recording records. When investigating alternatives, duplicate the session, keep other inputs fixed and save separate committed RUNs. Their provenance records `reverse_sensor_assignment: False` for Off and `True` for On. A more plausible-looking curve does not establish the correct assignment.

**Checkpoint:** trial inclusion is intentional, QC warnings are understood, and calibration supports the selected trials. Do not select a sensor order merely because it produces a more attractive curve.

<a id="video"></a>

## Video — Track holders and register timing

### Reuse the saved tracking first

Choose the correct recording series and trial in **Video**. Load/select the reference tracking result before creating another. A saved Processing RUN keeps its own frozen tracking reference even if the Video editor selects a newer one. Keep the original tracking when testing only an IMU-processing parameter.

### To create a new tracking revision

1. **Open video…** for the matching E1/E2/E3 recording. Inspect orientation and playback. Use source presentation timestamps; frame number divided by a nominal frame rate is not reliable timing for variable-rate recordings.
2. In **Video preparation**, review the holder ROI, padding and analysis interval. Keep the entire intended movement and all holders within the reviewed region. Review neutral and movement markers where used. ROI selection does not edit the original video.
3. In **Holder geometry**, enter the measured rear-edge height, parallel and perpendicular sensor-centre offsets, edge-facing side and anterior direction. Confirm dimensions only when independently known. Review the common reference edge used for scale; do not substitute an assumed holder size.
4. In **Holders edges mapping**, choose a clear frame and **Use current frame**. Map S1 through S8 in physical order, clicking each lower endpoint then its upper endpoint: 16 points for eight holders. Review identity, facing and inferred centres. S1 is cranial; S8 is the base. Do not map invisible edges as if observed.
5. In **Tracking backend**, match the reference backend, checkpoint, preprocessing and direction/correction settings when reproducing a result. Different available trackers are alternatives, not interchangeable reproduction settings. Check the selected backend's local dependencies before starting a full recording.
6. Choose the tracking interval and click **Track holder edges**. Review **Tracking Analysis**: chain overlay, external angle/disagreement, per-sensor displacement and confidence/visibility. Inspect the whole recording, not just its first frame.
7. Where correction is supported, pause at a visible reference frame, correct the actual endpoints and use **Add/update reviewed keyframe**. Retrack explicitly to produce a new revision. Manual drafts do not alter a frozen tracking result.
8. For every IMU trial, use **Align** and the alignment controls to review its video segment start and timing. An estimated alignment is a proposal, not hardware synchronization. Verify the full movement and registration before committing Processing.

### Hand-off to other tabs

**Plausibility settings…** controls application-side checks for stretched or collapsed edges, endpoint jumps and abrupt rotation/reversal. New neural runs are checked automatically. For existing TAPNext++ results, **Check saved predictions** creates a separate checked revision without neural inference; the original stays in the history. Save the session to retain the new revision.

Flagged positions remain visible in yellow with a reason on hover. Use **Previous needing review** and **Next needing review** to visit them. They are excluded from calculations even if yellow-prediction draft inclusion is enabled. Review actual endpoints and add a reviewed keyframe, then retrack explicitly. Manual anchors are preserved. The checks are engineering review triggers, not proof of accuracy; normal motion or perspective may also need review.

Select the intended frozen **Tracking results** in Processing and separately in 3D. Confirm the backend, direction and date. Changed annotations or a newer Video result do not automatically update either consumer.

### Reuse all-series Video and 3D setup

Video's **Save session…** writes one `.videosetup.json` for all configured E-series sources: Video parameters, preparation, mapping/manual annotations and each source's 3D CAD setup and view settings. **Load session…** restores the matching source immediately and the other saved sources when you open them. Open a matching video first if the current video belongs to a different setup. Relocated videos must still have the exact saved content identity; changed videos require a new source workflow.

This is setup only: it does not contain tracking results, 3D chains, interference results or Processing RUNs. Restored CAD alignment must be confirmed before a new build. Review any timing-import warning against the trial and its IMU source. Use the main **Save session** control and Sessions export for completed results, not this setup file.

**Checkpoint:** geometry and identities are reviewed; each retained trial has the intended registration; lost/occluded observations remain marked missing; the tracking revision and session are saved. A model-predicted endpoint is not equivalent to a directly observed endpoint.

<a id="processing"></a>

## Processing — Create a committed multi-trial RUN

1. Confirm Data inclusion first. In **Processing**, choose an **Active trial**. Turn off **Live preview** while editing several settings if you do not want automatic previews.
2. Under **Compute estimators**, select the branches you need and set **Primary**. To repeat a result, match the reference's selected estimators and primary branch instead of assuming today's defaults reproduce it. Additional branches belong to the same RUN; they do not create additional participants. Include **Causal VQF** if you intend to use Timing Sensitivity, which requires that branch.
3. Review **Orientation**, **Geometry** and **Robust curve**. Relevant values include VQF τAcc, spatial tangent smoothing λ and Huber transition. Review sensor order, initial geometry anchor and reference frame. Advanced settings are always visible.
4. For the video-derived setup, select **Geometry source → Video mapping** and the exact **Tracking results** revision. Review trial-start coverage and the workbook-fallback policy. Fallback is not equivalent to video-derived geometry; inspect which source was actually used per trial. Never enable fallback merely to hide a failure.
5. Check video **Segment start** for each trial and the intended registration. Click **Preview** to inspect one trial. Review the sagittal reconstruction, synchronized traces, calibration and warnings across the movement.
6. After reviewing representative trials in every bout and direction, click **Commit full run**. This processes the Data-included trials, not just the active preview trial. Wait for completion; inspect failures and coverage.
7. Save the session and note the new RUN alias and full provenance. Select that committed RUN explicitly in the top bar before Methods or Analysis. A new RUN does not transfer an older Methods study to itself.

### Reuse Data and Processing setup

**Processing → Setup → Session → Save Session…** writes one `.processingsetup.json` file for all E-series. It includes Data trial inclusion and per-trial calibration windows, thresholds and review choices, plus Processing parameters, estimators, geometry and all trial/video segment mappings. **Load Session…** restores both tabs against matching source data.

This is setup only: no calculated results or calibration acceptance evidence are transferred, and loading does not start calculations. Review the restored setup, then explicitly Preview or Commit full run. Matching IMU/video identities are required; a hash mismatch is not a permission to relabel a different input. For retained results use the main Sessions save/export tools; revision history remains in the session library.

### Interpreting the reconstruction

Robust spatial and discrete baseline trajectories describe the same external sensor chain through different reconstructions. S8/C7 is the fixed relative origin; the sagittal display uses anterior +X and cranial +Y. World translation, skin slip and vertebral positions are not recovered by making the curve smoother.

**Checkpoint:** a committed RUN contains the planned trials and estimator branches, with the intended calibration, geometry, tracking and timing—not merely a preview.

<a id="model3d"></a>

## 3D — Align CAD and inspect interferences

1. In **3D**, choose the exact **Tracking results** revision. To inspect retained results, load the compatible saved model sidecar rather than rebuilding it.
2. Expand **Setup** and use **Add holder CAD…** or **Load model sidecar…**. Verify the actual model and dimensions. STEP import needs the supported local CAD conversion tools; a schematic substitute cannot reproduce a mesh-based result.
3. Choose the intended **Projection plane** (XY, XZ or YZ) and check the preview, not just the selector label. Under **Two vertices**, select the CAD endpoints corresponding to video lower → upper. **Reverse** changes their order.
4. Use **Set CAD sensor centre…** to review the physical sensing-centre landmark in CAD coordinates. Determine all three coordinates using the supported projections or coordinate entry; a single projection cannot establish hidden depth.
5. Review **3D models per sensor…**, **Model snapping point**, **Forward/back offset** and **Rotation (+ clockwise)** against the retained setup. Centers anchors the CAD sensing centre; Edges anchors the mapped edge midpoint. Offsets/rotation are explicit modelling choices, not measurements of out-of-plane motion.
6. Review **Interference scale…** and **Show model contour**. Confirm alignment on the video, then use **Confirm alignment and build**. Changed registration or tracking requires a new build; it does not revise an older sidecar.
7. Replay synchronized video/model frames. **XY / XZ / YZ**, **Iso**, **Flip**, **Fit** and **View options** change the display camera, not calibration.
8. Expand **Interferences analysis**. Inspect event frames, timeline, heatmap and missing-data states. The timeline cursor follows the current video frame; **Previous correction** and **Next correction** move between mapped corrections. Save the session and use the available sidecar/analysis exports to preserve the mesh, source identities, settings and numerical diagnostics.

**Incremental rebuild:** after editing tracking, use **Confirm alignment and build** again. When a compatible previous sidecar is available, the app verifies it and reuses unchanged holder poses and overlap frames; changed or new frames are recalculated. Progress and the completion message show reused/recalculated overlap-frame counts. Events and summaries are always regenerated for the current interval. Changes to shared geometry, scale, assignments or diagnostic settings invalidate dependent calculations. Older sidecars without reuse metadata, or unavailable/incompatible caches, require a full build. This does not rerun neural tracking or fill missing points. Save the new session/result as usual.

**Checkpoint:** the saved sidecar identifies the intended tracking revision, projection, CAD edge and centre, with reviewed contours and explicit assumptions.

**Limit:** this is a planar video-driven model, not measured 3D motion. Projected overlap is not proof of physical collision. Missing tracking must not be turned into a continuing model trajectory.

<a id="methods"></a>

## Methods — Parameter and timing sensitivity

### First select the correct parent RUN

Use the committed RUN in the top bar. The parameter-study selector lists matching executions first, followed by studies from other parent RUNs. Labels use **RUN-YYYYMMDD-N-S**: the original parent RUN followed by the retained study number. Historical status and exact source identities are available in the tooltip and **Run details**. Select an older study explicitly to inspect or export it without changing the top-bar RUN. It does not complete Methods review for that RUN. Do not rename an old study's source to make it appear current. **Parameter sensitivity currently has no visible estimator selector**; its binding and recorded manifest determine the branch. Verify the estimator in the reference execution and proposed configuration before comparing them.

### Parameter sensitivity

1. Open **Parameter sensitivity**. Show setup if collapsed. Choose the shared cohort or an explicit trial selection and verify every intended trial. Keep **Processing RUN configuration** as the comparison reference for the study.
2. Review **Variants** and enter comma-separated parameter values. An example VQF grid is τAcc = **1.5, 3, 6 s**, spatial λ = **0, 0.2, 0.5**, Huber = **1.5, 3, 6°**. These are illustrative, not required settings; use the exact reference values to repeat a saved study, or declare your own values to investigate sensitivity. τAcc is unavailable for estimators to which it does not apply.
3. The example produces 27 grid cells plus a nominal baseline for every selected trial: with 22 trials, **616 attempts**. Other grids, trial selections or estimator branches change this count. The baseline uses the parent RUN's saved parameters. Missing or failed attempts are not zero-valued results.
4. Click **Check setup**, resolve missing source or frozen-calibration/geometry requirements, then **Run offline comparison**. No study runs merely by opening the tab.
5. Inspect **Plots**, **Metrics** and **Run details**. Joint effects and single-parameter slices use the same saved grid. Use **Render** after selecting the desired view/held values. At λ = 0, Huber weighting is inactive.
6. Save the session and use **Export bundle…** for a portable numerical study. Keep the exact execution receipt, trial coverage and warnings with the figures.

### Timing Sensitivity

1. Select the intended committed RUN in the top bar. Timing Sensitivity uses its **Causal VQF** branch; there is no separate RUN/estimator selection row. A RUN without this branch is unavailable rather than silently substituted.
2. Set **± range** and **Step** in milliseconds. For a ±1000 ms sweep in 100 ms steps, enter 1000 and 100, giving 21 offsets including zero. Use the retained study's actual values when reproducing it.
3. Choose trials from the checkbox dropdown; all trials in the RUN are selected by default. An empty selection cannot calculate. Click **Calculate timing sensitivity**.
4. The IMU reconstruction, calibration, geometry and scale stay fixed. Positive offsets sample video later: video time = saved mapped time + offset. This tests timing sensitivity; it does not estimate a recommended correction or rerun Processing.
5. Inspect **Run results → Expand** for trial status and common coverage. The curves use common support across offsets. Median/IQR describe trial spread, not confidence intervals. Fixed S8 is excluded from the position-error summary.
6. Saved sweeps have parent-based labels such as **RUN-20260927-3-1** and **RUN-20260927-3-2**. The final suffix is the local sweep number, not a new Processing RUN. Hover for the exact source. Save and use **Export figure and data…**.

### Compare a baseline with your changed RUN

In **Compare saved runs**, select the retained baseline and new numerical RUNs. Verify their trial inclusion, estimator branches, units, calibration, geometry, tracking and timing before attributing a difference to your chosen parameter. Compare the numbers together with validity masks, coverage and failure/warning records; fewer visible samples can change a summary. When several inputs differ, this is a confounded historical comparison—not a controlled parameter sweep.

<a id="analysis"></a>

## Analysis — Inspect, generate and export figures

1. Select the intended committed RUN in the top bar. Expand **Analysis cohort and visible traces**, choose the cohort and visible traces, then click **Apply cohort / visibility**. Visible traces must belong to the cohort. Hiding a curve is not the same as excluding its trial from the statistical cohort. Review the figure style and per-series **Video tracking results**: the Processing default uses the RUN's binding; selecting an alternative changes Analysis only, keeping the RUN's timing and IMU geometry fixed.
2. Browse **Trajectories**, **Distributions**, **Repeatability**, **Geometry** and **Supplementary**. Select the required figure. Saved artwork may open without loading its numerical arrays or recomputing the study.
3. Use **Generate selected** for one figure, **Generate all** for enabled figures across the tabs, or **Re-generate all** to rebuild enabled artwork even when a cached version exists. Figure generation does not rerun Processing or Methods.
4. Choose a figure style to suit your output and regenerate after changing it. **Style 3**, for example, uses 180 mm width and 300 dpi PNG/TIFF with compact labels and hidden overall titles. Custom per-figure styles may override the profile; verify the exported specifications. Styling changes presentation, not calculated results.
5. Check labels, units, trial coverage, colours, panel layout and missing values. **Dashed connections** affects figures with paired connections; it has no effect on plots without them.
6. **Export selected figure…** copies the generated standard figure and its source-bound export files. **Export all** exports available generated figures; inspect its report/manifest for skipped or missing parts. Save the session after generating artwork so the selected sources and figures can be reopened.

### Interactive view versus standard artwork

**Enable interactive view** opens the selected figure's data for zoom, pan and curve visibility without rerunning the study. Use the plot-controls option in **View** to show navigation tools/checklists, including Timing Sensitivity.

**Export current view…** is available when an interactive view is ready. It exports that exploratory view, including supported view changes, separately from the standard saved artwork. Give exploratory exports distinct names so they are not mistaken for unchanged standard figures. Both controls are available in Supplementary too.

### Read distributions and repeatability

To regenerate the manuscript set, use the main Analysis tab, select the intended committed RUN, show the complete chosen cohort and generate its source plots at 180 mm (Style 3). Choose Export all. Figure 2 uses supplied workflow artwork. Figures 3–10 use the selected sources. Figure 1 is supplied separately. Figure 10 requires the 27 native parameter trajectories and their receipt for this exact RUN. Check Article/manifest.json for skipped figures and use View manuscript figures… for the assembled PDF when available. Figure 9 measures start-referenced displacement-vector RMS. The Methods timing display also reports angle and position errors.

One dot is one trial in the movement distribution plots. In Figure 6 the black dots are means with pointwise 95% confidence intervals. In the middle row of Figure 8 each coloured dot represents a layout, the diamond is the median, and the whiskers span the full layout range. **Combined · both directions** retains both movement branches; check their direction labels and normalization. E1/E2/E3 identify recording bouts from the same participant/session. Their distributions and repeatability describe this recording, not independent participants or population uncertainty. A median/IQR is not a confidence interval.

S8/C7 defines the fixed relative origin, so its displayed displacement is zero. This does not establish that C7 stayed still in the room. Sensor displacement magnitude is non-negative; use exported anterior/cranial components when direction matters. Trace visibility and zoom do not change the statistical cohort.

### Methods figures and export names

The **Analysis → Supplementary** tab's S1–S3 generate from the **latest retained parameter study**; S4 generates from the **latest saved timing sweep**. They use those executions' full original Methods cohorts, not the current Analysis filters. Check the generated source specification: the current top-bar RUN or a visible historical Methods selection alone does not guarantee it is the source used for new Supplementary artwork. Existing saved artwork retains its own source.

**Naming note:** Trajectories **A3.1–A3.6** and **A5.1–A5.6** are recording blocks, separate from the Methods figures above. The existing **Article/Supplementary** export folder keeps their filenames **Figure_S1.tiff … Figure_S12.tiff**, not the combined A3/A5 images.

**Checkpoint:** standard exports include the intended source, cohort, style and complete panel set. Save the session after artwork generation.

<a id="checks"></a>

## Troubleshooting — When a result is missing or a step is blocked

| Symptom | Check before changing anything |
| --- | --- |
| No parameter study for the current RUN | Look for an entry named for the original source, or choose its original parent committed RUN. Check the retained execution's branch and exact receipt. A study from another RUN must not be relabelled to make it visible. |
| Timing calculation unavailable | Select a committed RUN containing Causal VQF, choose at least one trial, and inspect missing video registration or common coverage. Expand Run results to see per-trial reasons. |
| DTW alignment unavailable | The DTW adapter is not implemented in this build. Use the available event-locked linear-phase or absolute-time view, with its stated timing assumptions. No substitute DTW curve is calculated. |
| Methods Check setup fails | Read the missing prerequisite. Verify parent cohort, source hashes, frozen calibration/axes and geometry. A legacy RUN without required frozen evidence may need a new Processing run, not a bypass. |
| Setup file refuses a video or IMU source | Restore the matching original data or use a correctly configured new experiment. A relocated file must remain byte-identical; a similar-looking, re-encoded or anonymized file is a different source. |
| Parameter edit has not changed a displayed curve | Check whether the curve belongs to an older saved RUN. Setup changes require Preview/Commit; selecting cached results does not recalculate them. |
| Find candidates is disabled | Immediate candidate search is unavailable. Automatic selection runs during explicit Processing; use reviewed bounds and Validate in Processing for a manual calibration request. |
| Figures missing from an export | Check enabled figures, selected sources, retained Methods studies and generated artwork. Read the export manifest's skipped entries. Old cached artwork may lack TIFF; regenerate the affected figures with the intended export style. |
| Interactive/export-view button disabled | Select a figure with available numerical data and enable its interactive view. Standard artwork can remain viewable even when the corresponding interactive source is unavailable. |
| Tracking starts with missing inputs | Check source video, measured dimensions, 16 edge points, frame interval and backend/checkpoint availability. Do not silently switch backend to claim the same reproduction. |
| Correction has not changed plots | A manual draft is not a tracking revision. Review, retrack, select the new revision, then rebuild/reprocess affected consumers. Keep the previous results as historical evidence. |
| 3D projection/contour looks wrong | Check exact sidecar/tracking revision, projection plane, endpoint order, sensor centre and snapping point. Preserve the saved setup before remapping; camera orientation and CAD registration are different. |
| Not loaded / waiting / unverified | Saved numerical workspaces load on demand. Opening a tab can load evidence without recalculating. A historical review mark is not confirmation that today's inputs are available or unchanged. |
| Save fails or memory is under pressure | Keep the app open if it holds the only completed result. Preserve a verified bundle/session export before restarting. A settings recovery draft alone does not contain new numerical results. |

### Useful controls

- **F1:** this guide. **Ctrl+F:** search all guide tabs; Enter finds the next match.
- **Expand / Collapse:** show or hide a section without recalculation.
- **View:** top-bar visibility, interface size and Analysis/Methods plot controls.
- **Help → Open loading logs folder…:** diagnostics for slow or failed loading.
- **Sessions → Runs & Results:** retained runs and reproducibility exports.
- **Browse saved numerical results…:** inspect arrays and missing-data masks.

When reporting a problem, include the app version, session revision, full source identities, exact error, relevant loading log and steps to reproduce. Remove personal paths or identifiers before sharing publicly. Do not send participant video unless its sharing is authorized.
