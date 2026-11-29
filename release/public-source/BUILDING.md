# Running and building IMUlyzer 1.0.0

Use Windows x64 and Python 3.12. Install the development extras as shown in README.
`requirements-lock.txt` records the existing development environment; it is not a
complete recipe for the portable's custom native libraries or tracking runtimes.

## Study inputs

Use the final distribution's approved deidentified dataset and trial manifest.
Place the matching manifest at `config/trials.json`; its schema is included.
Pass the directory containing `measurments/` explicitly:

```powershell
.\.venv\Scripts\python.exe -m cervical_imu_lab --repo-root C:\IMUlyzer-study
```

The spelling `measurments` is the application's existing layout. Open an imported
copy of Public in a separate session library, preserving the reference archive.
For an isolated working library, set `CERVICAL_IMU_SESSION_ROOT` for that process.
Source-only startup uses `--demo` until study inputs are supplied.

## Tests

Tests use disposable sessions and default to offscreen Qt. Some integration tests
require the separately supplied study dataset or build/licence evidence.
The native-file audit tests additionally need `pefile`; install the separate
source-check requirements before collecting the complete suite.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-source-checks.txt
.\.venv\Scripts\python.exe -m pytest --collect-only -q
.\.venv\Scripts\python.exe -m pytest tests/test_public_source_export.py tests/test_apache_release_policy.py tests/test_neural_public_release.py tests/test_video_neural_resolution_protocol.py tests/test_video_neural_lifecycle.py -q
```

## Portable build and full tracking runtime

`build_windows_bundle.ps1` builds the base app with PyInstaller; `build_windows.ps1`
is the alternative Nuitka recipe. They intentionally do not embed neural runtimes
inside the base Python bundle. Those runtimes are separately assembled and included
in the complete portable distribution, not omitted from the release.

Use an isolated reviewed build environment and explicit packaging-tools directory.
The build scripts enforce native-component policy and collect licensing evidence.
Reconstruct custom native dependencies using the matching source materials and
recipes supplied with the final release; ordinary wheels are not proof of parity.

```powershell
.\build_windows_bundle.ps1 -PythonExe .\.venv\Scripts\python.exe -PackagingToolsDir .\.packaging-tools -OutputDir .\build-output
```

`scripts/GpuPackageLauncher.cs` and `scripts/gpu_package_launcher.ps1` preserve the
full-runtime launcher's editable source. `scripts/integrate_gpu_package.py` is a
preserved historical assembly recipe; its exact evidence-file prerequisites must
be supplied for each new build. Runtime staging, registration and audit tools
are included. The portable ships the reviewed runtime inputs and their terms.
Some retained audit utilities have historical evidence-directory defaults; they
contain no evidence payload and their classifications are not current clearance.

The portable's RELEASE_MANIFEST.json and SHA256SUMS.txt identify the executables,
worker payload, sources, dataset and session shipped in the final 1.0.0 release.
Verify a copy against these hashes. A new build requires its own verification.
