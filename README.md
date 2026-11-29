# IMUlyzer

IMUlyzer 1.0.0 is a Windows/PySide6 research workbench for IMU processing,
video holder tracking, saved 3D holder models, sensitivity studies and figure export.
It estimates an external sensor-centre curve relative to S8/C7. It does not
measure vertebral position or establish clinical or anatomical accuracy.

## Release status and contents

[IMUlyzer 1.0.0 Windows portable and complete study data on Zenodo](https://doi.org/10.5281/zenodo.24657631)

The final Windows x64 release, **IMUlyzer-1.0.0-Windows-x64-full.zip**, contains the ready-to-run Windows
application and the complete deidentified dataset used in *External Segment-Based
Cervical Motion Analysis*. It includes the IMU recordings for all 22 trials,
the three study videos (E1–E3), the saved Public session with tracking and analysis
results, and all ten approved article figures. The ZIP also includes the tracking
runtimes, model checkpoints, editable source code and component licences.

This GitHub repository contains the application and worker source, tests, configuration
schema, build tools and documentation. The synthetic demo runs from source.

## What you can do

- Open a saved study and inspect its inputs, calibration, processing parameters and results.
- Compare IMU-derived sensor chains with tracked video measurements across trials.
- Inspect saved holder models and projected interference diagnostics.
- Explore parameter and video-timing sensitivity for an explicitly selected RUN.
- Generate and export figures together with numerical evidence and source identities.

The included study configuration covers 22 trials in three series (E1–E3), with
eight sensors (S1–S8). The synthetic demo is available from source without study
files. Loading a different corpus requires compatible trial configuration and
source bindings; this is not an arbitrary CSV-import tool.

Copyright 2026 Sergejs Burtovojs. Project-owned code is licensed under
[Apache-2.0](LICENSE); see [NOTICE](NOTICE) and [licence scope](LICENSE_SCOPE.md).

## Start with saved results

Extract the complete Windows x64 ZIP to a writable folder and start IMUlyzer.exe.
The portable includes the matching dataset and saved Public session.

1. Open **Public** in **Sessions**, then select the intended committed RUN.
2. Inspect **Processing**, the E1/E2/E3 **Video** results and compatible **3D** results.
3. In **Methods**, select the parameter/timing executions associated with that RUN;
   inspect **Run details** to confirm their source.
4. Open **Analysis** to view or generate artwork from the selected results.

To rerun or change parameters, duplicate the reference session first. The
[User's Guide](docs/USER_GUIDE.md) explains which stages need recalculation and how
to preserve the reference. Viewing saved results does not require retracking.

## Run from source

Use Python 3.12 on Windows x64 in a fresh environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[orientation,model3d,test]"
.\.venv\Scripts\python.exe -m cervical_imu_lab --demo
```

The demo is synthetic. To work with the study, use copies of the approved data,
Public session and matching trial configuration from the full distribution;
follow [BUILDING.md](BUILDING.md). Do not treat demo output as study evidence.

The [User's Guide](docs/USER_GUIDE.md) explains saved results, reruns and changed
parameters. [Architecture](docs/ARCHITECTURE.md) and the
[scientific contract](docs/SCIENTIFIC_CONTRACT.md) describe the computational scope.

## Tracking and packaging

Project-owned tracking adapters and isolated worker source are included.
Third-party tracker code, checkpoints and runtime libraries retain upstream terms.
The portable includes the reviewed runtime packs and matching notices.
See [BUILDING.md](BUILDING.md) for build instructions and verification scope.

## Source identity

`SOURCE_MANIFEST.json` records every exported file hash and the originating private
development commit. The file hashes identify the source distributed with version 1.0.0.
Source generation and validation are
described in [release/PUBLIC_SOURCE.md](release/PUBLIC_SOURCE.md).

## Cite IMUlyzer

Burtovojs, S., & Burtovaja, N. (2026). *IMUlyzer: Software for External
Segment-Based Cervical Motion Analysis* (Version 1.0.0) [Computer software].
Zenodo. [10.5281/zenodo.24657631](https://doi.org/10.5281/zenodo.24657631).

[CITATION.cff](CITATION.cff) provides the machine-readable citation. When
reporting results, also identify the source commit, dataset, session and RUN used.

## Report a problem or suggest a change

Use the repository issue forms:

- **Bug report** for startup, saved-session loading, tracking/runtime, UI or export failures.
- **Result or reproducibility question** for unexpected numerical output or source mismatches.
- **Feature or figure request** for a new workflow, plot or presentation change.

Include the app version/source commit, affected tab, steps and exact error. For
result questions, include trial IDs, units and the selected RUN/tracking/Methods
identities where available. A small synthetic reproducer is preferable to a full
session archive. Review logs and screenshots before sharing; omit identifying
recordings, credentials and personal filesystem paths.

## Interpretation

Agreement with registered video describes agreement under the selected processing,
geometry and timing assumptions. Tracking confidence, passing checks or a plausible
curve do not establish measurement accuracy. Model interference is a projected
diagnostic, not a measurement of physical penetration. See the
[scientific contract](docs/SCIENTIFIC_CONTRACT.md) for the scope and limitations.
