# Isolated build preparation — IMUlyzer 1.0.0

Prepared 1 November 2026. Three local build environments are ready. This is not a newly assembled portable or a release freeze. The normal app, registered tracking workers, study inputs and saved results were not changed.

## Prepared environments

Paths below are relative to `local app/artifacts/isolated-build-20261101/`.

| Environment | Interpreter | Installed distributions | Purpose |
|---|---|---:|---|
| `environments/application/Scripts/python.exe` | CPython 3.12.10 x64 | 67 | App 1.0.0, orientation, 3D, tests and packaging tools |
| `environments/torch/Scripts/python.exe` | CPython 3.12.10 x64 | 24 | Curated TAP PyTorch/CUDA build profile |
| `environments/jax/Scripts/python.exe` | CPython 3.12.10 x64 | 18 | Curated TAP JAX CPU build profile |

The application wheel was built from the maintained source and installed without dependencies from a local wheel. Its SHA-256 and version are in `application-installed.json`. The original working environment was not upgraded. Torch uses setuptools 78.1.0 to satisfy its `<82` constraint; the application's build tools use setuptools 84.0.0. CoTracker, SpatialTracker and alternate Qt bindings are not included in these profiles.

These venvs have no system site packages or user-site imports. They use the host's CPython base interpreter and must **not** be copied to recipients as portable workers. Construct standalone interpreters/workers in the final assembly step. See [Python's venv documentation](https://docs.python.org/3.12/library/venv.html).

## Reproducibility and native dependencies

The environments were created with `venv --without-pip`, then populated from explicit dependency closures using hash-verified, RECORD-owned files from retained curated packages. This preserves the previously reviewed custom FFmpeg/PyAV and IPP-free OpenCV binaries. It is not a fresh installation of arbitrary upstream wheels with the same version numbers.

`locks/*.txt` records dependency/tool versions; `*-seed-manifest.json` records source and installed file hashes. These are not upstream wheel hash lockfiles. The application itself is recorded separately in `application-installed.json`. Do not substitute stock `av` or `opencv-python` wheels merely because their versions match. Native binaries, component source mappings, patches, recipes and notices must remain a matched set.

The maintained preparer is `scripts/prepare_isolated_build.py`. From the normal app, with the current CPython 3.12.10 environment and retained September seed artifacts available, prepare a **new** output directory:

```powershell
& .\.venv\Scripts\python.exe .\scripts\prepare_isolated_build.py --output .\artifacts\isolated-build-NEW
```

This is an internal preparation recipe dependent on retained local seed artifacts, not yet a recipient-facing source-only rebuild procedure. It rejects existing outputs by default. Its recovery option is for an interrupted preparation, not for refreshing a completed environment. Rebuild the app wheel from the approved source after further figure-code changes, and refresh inventory and tests before packaging. Do not silently update package versions in an existing qualified environment.

For each profile, run `python -I -m pip check` and `scripts/check_isolated_build.py --profile PROFILE --build-root BUILD_DIRECTORY --output NEW_REPORT.json`. The check uses synthetic arrays and offscreen rendering; it never runs study processing or neural inference. Import checks verify module locations and loaded native-library paths. A Microsoft-signed Defender inspection module is recorded separately from shipped dependencies.

## Future application build entry point

The existing `build_windows_bundle.ps1` accepts explicit `-PythonExe` and `-PackagingToolsDir`. Point both to the application environment and use a new output directory. Keep its environment/video guards enabled; do not use `-LightPortable` or `-AllowDevelopmentEnvironment` for the intended full release. This command builds only the application bundle, not the complete data/runtime distribution. Assembly of standalone tracking workers, all eight approved TAP configurations/checkpoints, the Public study and matching source still follows the [full packaging specification](FULL_PACKAGING_SPECIFICATION.md).

The final build must regenerate its dependency/notices inventory from the actual outgoing files, not ship this entire internal audit folder. Historical build-profile licence/source evidence is in [build-candidate-20261101](../licensing/build-candidate-20261101/README.md). In particular, a PySide wrapper source archive is not a substitute for the relevant Qt module sources, embedded libraries and replacement materials. Preserve proprietary vendor terms and required acceptance mechanisms without accepting them on a recipient's behalf.

## Verification and remaining gates

All three dependency checks, isolated imports, restricted-PATH native-library checks and bounded synthetic checks passed. The application passed 58 focused tests. See [the preparation report](../artifacts/isolated-build-20261101/REPORT.md) for exact evidence and preserved input/result hashes.

The following tasks were outside this environment-preparation step: final portable/runtime assembly, exact shipped-module/source and licence review, source-to-binary parity, relocation and restart checks, all eight tracking configuration execution tests, and clean-Windows qualification. No full study rerun, final package qualification, publication or DOI action was performed here.
