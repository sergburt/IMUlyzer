# IMUlyzer 1.0.0 — full distribution specification

IMUlyzer 1.0.0 is the approved final release. This document preserves the engineering plan of 1 November 2026. The portable’s RELEASE_MANIFEST.json and SHA256SUMS.txt identify the delivered files.

At the time of the inventory, the three [isolated build environments](ISOLATED_BUILD_ENVIRONMENTS.md) were ready and had passed focused checks. Refreshed [build-profile licence/source materials](../licensing/build-candidate-20261101/README.md) describe those environments. The development-environment observations below remain historical inventory evidence; they are not the new build-profile counts. The portable was assembled later.

This specifies the complete distribution, including the deidentified study, saved results, approved tracking runtimes and checkpoints, and matching editable source. Earlier lightweight test packages do not define this release. Continue maintaining the normal app; generate disposable staging directories from an approved snapshot. Do not maintain a second edited application.

## 1. Deliverables and boundaries

| Deliverable | Required content |
|---|---|
| Full Windows x64 portable | Application, Python/runtime dependencies needed by every supported feature, orientation and 3D support, all eight TAP configurations below, checkpoints, native libraries, launcher and recipient terms |
| Complete study | All 22 deidentified IMU recordings, coordinate workbook, current E1/E2/E3 MOVs, holder CAD, approved configuration and supporting referenced study files |
| Reference results | Compacted Public session with the selected RUN, all three tracking results and 3D sidecars, Methods parameters, Timing, Analysis, styles and export receipt/dependencies |
| Readable exports | Current article and supplementary figures, associated numeric data, specifications, selections and provenance, without requiring a rerun |
| Matching editable source | Application/workers/launcher/build scripts/tests/docs, dependency locks and build instructions; component source, patches and replacement materials required by their licences |
| Release evidence | File manifests and SHA-256 sums, input/result identity index, software inventory, version/build metadata, acceptance report, known limitations and release notes |

Project-owned source is Apache-2.0. Third-party software, checkpoints, data and CAD retain their own terms; do not apply one blanket licence to the complete package. Source publication and full-payload archival are distinct deliverables.

Do not include other sessions, retired results, development Git history, credentials, personal preferences, internal audit folders, temporary inference data, model caches, private/original recordings or arbitrary contents of `outputs/`. Include files through an explicit reviewed allowlist, never by copying the whole development workspace or environment.

## 2. Study and result selection at planning time

These are the inputs identified during planning. If figures or their source change, revise the selection and regenerate the manifests.

| Item | Planned identity / required preservation |
|---|---|
| Public | Session `050934a8-cf15-4f5c-a61f-cfbc17a586c5`, revision **1**, saved 2026-10-30 10:39:45 UTC |
| Processing | `RUN-20261029-110833-42db34fff7-5816e726`, display `RUN-20261029-1`, generation 11; 22 trials |
| Frozen result | `stage14.figure_result.v1`: `e382256dc9d581904bc1c327adcf1e67012283fb51d79dfef15b07d1a5a2eaf8` |
| Parameter Methods | `comparison_0005.imucmp`; complete, **616 records**, parent is the above RUN with Causal VQF |
| Timing | **22 trials**; digest `7269c7bff738607db0ae6ec23b741c085fe45d2674bdcf6eb7d9630b0c289757`; same RUN / Causal VQF |
| Analysis | 37 standard plus 4 Methods/Timing figures; preserve numeric data and selection/style/specification with artwork |
| Article exports | Currently **18 main + 12 supplementary TIFFs**, verified RGB, 300 dpi, nominal 180 mm width |
| Snapshot | 633 files including manifest, 911,134,645 bytes; all recorded file hashes verified |

Snapshot payload SHA-256: `798121ba65b4659fea24eea1a47b6a1773183cdc14c89892e2d43c9c7c81b8f1`.
Snapshot manifest SHA-256: `2386f63fd6ee89057e2d86480176060cf37f937b7e78a66df57f1064565c25d1`.

| Series | Current MOV SHA-256 | Tracking revision |
|---|---|---|
| E1 | `7185a45dd992a23a27fbfbe14a4c87ea76656662af6e0dcaec8300937361346f` | `0c7bd22e-c42f-42d5-b208-41491a9de1f3` |
| E2 | `3ed2909242222e46dabb4ba756752188b2ddbc02987dafab09fb7fcecd5d0e15` | `cfaf1529-65d4-46b7-af6c-1e679b3b834f` |
| E3 | `974c94ccb7ca038040d5a3168c847bc180ba1d02707a796298b0ecaacf090d7c` | `1c9c0078-12d1-4fae-a7d0-164b810145d5` |

Methods artwork S1–S3 matches the retained comparison manifest/execution; S4 matches the retained Timing digest. Preserve existing review/publication flags (including Methods `clean_publication_allowed=false`); packaging does not override them.

The exact file-level study/snapshot/checkpoint allowlists and current 3D identities are recorded in the accompanying internal inventory. Package all dependencies of the selected latest results; deleting a history label does not make a referenced dataset dispensable. Preserve frozen calibration intervals and processing parameters as saved; no recalibration or inference is part of packaging.

### Current versus historical study inputs

The historical inventory contained **36 files, 1,009,694,416 bytes**: 22 CSVs, one coordinate workbook, three current Public MOVs, one holder STEP, two configuration files, three older deidentified MP4s and four referenced historical audit files (one PNG, three landmark CSVs).

The current local portable includes the three Public MOVs for fresh discovery and restored sessions. The release input selector omits the three earlier MP4 encodings and pins the current trial configuration. Keep source-transfer identities and optional historical landmark evidence associated with their original sources.

Container inspection found no audio streams in the six inventoried videos and no populated workbook core properties. This is metadata triage only. Full visual, tabular, consent/redistribution and nested-artifact privacy review remains a release gate. The saved payload still contains development-machine paths.

## 3. Dependency inventory and build policy

Observed development environments are evidence for selecting dependencies, **not directly redistributable portable environments**. All three report Python 3.12.10 x64; the app uses a Windows Store base interpreter and enables system site packages. Copying its `.venv` would preserve external dependencies and unrelated packages.

| Observed environment | Distribution records | Native files inventoried | Installed-record bytes | Required treatment |
|---|---:|---:|---:|---|
| Application | 137 | 1,694 | 2,708,721,975 | Resolve/build in isolated environment; include base, orientation and model3d dependencies |
| Torch worker | 25 | 106 | 4,622,242,985 | Separate relocatable worker profile; curate development-only/CoTracker components |
| JAX worker | 16 | 165 | 532,441,842 | Separate relocatable CPU TAPIR-online profile |

These are installed-file observations, not compressed release sizes, and exclude some interpreter/source/package overhead. Licence/source materials are additional. Do not add these numbers and advertise the result as a measured final download size.

Main observed versions include PySide6 6.11.0, NumPy 2.4.3, SciPy 1.17.1, pandas 3.0.2, matplotlib 3.10.8, PyAV 18.1.0, OpenCV 4.14.0.94, VQF 2.1.2, VTK 9.6.1, PyVista 0.47.3, PyVistaQt 0.11.4 and pyqtgraph 0.14.0. Build tooling must be locked separately from shipped dependencies, including the selected PyInstaller or Nuitka toolchain, compiler and SDK.

Observed Torch profile: torch 2.12.1+cu126, torchvision 0.27.1+cu126, tapnet 0.1.0, NumPy 2.5.2 and headless OpenCV 5.0.0.93. Observed JAX profile: jax/jaxlib 0.11.1, dm-haiku 0.0.17, optax 0.2.8, NumPy 2.5.3, SciPy 1.18.1 and OpenCV 5.0.0.93. Preserve profile isolation; do not merge their incompatible dependency selections into the app environment.

Current dependency lock entries match the installed app versions, but **81 installed distribution records are not in that lock**. Examples include PyQt5/PyQt6, web/cloud tooling and a second OpenCV distribution. **92 records differ from or are absent in the historical licence inventory**; this includes unrelated extras, not necessarily 92 required upgrades. Editable package metadata still says `cervical-imu-lab 0.3.0`, while maintained code/project metadata says **1.0.0**. A clean installation/build must produce consistent 1.0.0 metadata.

Required build steps:

1. Select and pin the approved direct and transitive dependencies for each of the three environments. Record wheel/source hashes, download origins and build provenance. Keep test/build-only dependencies separate.
2. Create isolated x64 environments with system-site access disabled. Do not use `AllowDevelopmentEnvironment` for a release build. Rebuild the project metadata from the frozen source.
3. Include the full UI, video decoding, VQF, 3D and neural-worker capabilities. Test FFmpeg/native libraries actually shipped, not only installed metadata. Do not silently retain extra GUI frameworks, unused packages or development plugins.
4. Inventory the built executable, DLLs/PYDs, wheels, checkpoint files, Python distributions and launcher. Generate a new component SBOM/inventory with component versions, hashes, dependencies, licence/source links and any modifications.
5. Review actual bundled Qt/FFmpeg/OpenCV/VTK, Python, Torch/CUDA and other native components against their applicable terms; supply exact notices, matching required sources/patches, build and library-replacement materials and recipient terms. A package metadata licence string is not redistribution clearance.

The retained licence inventory/source collection is useful evidence (2,236,245,189 bytes observed), but describes an older package. Match it component by component against the new build rather than stamping it current.

## 4. Full tracking-runtime scope

Classical KLT, Advanced KLT and multipass KLT/ECC functionality belongs to the base OpenCV application. The full approved neural scope comprises these **eight** configurations:

| Configuration | Registration namespace | Observed execution profile | Checkpoint / bytes |
|---|---|---|---|
| TAPIR offline | `tapir_offline/manifest.json` | Torch / CUDA | `tapir_checkpoint_panning.pt` / 124,348,474 |
| BootsTAPIR | `bootstapir/manifest.json` | Torch / CUDA | `bootstapir_checkpoint_v2.pt` / 218,886,140 |
| TAPIR online | `tapir_online/manifest.json` | JAX / CPU | `causal_tapir_checkpoint.npy` / 127,043,639 |
| BootsTAPIR online | `bootstapir_online/manifest.json` | Torch / CUDA | `causal_bootstapir_checkpoint.pt` / 218,887,028 |
| TAPNext base | `tapnext_base/manifest.json` | Torch / CUDA | `tapnext_ckpt.npz` / 776,980,182 |
| BootsTAPNext | `bootstapnext/manifest.json` | Torch / CUDA | `bootstapnext_ckpt.npz` / 776,980,182 |
| TAPNext++ 256 | `tapnext/manifest.json` | Torch / CUDA | `tapnextpp_ckpt.pt` / 2,532,282,370 |
| TAPNext++ 512 | `tapnext/manifest-512.json` | Torch / CUDA | `tapnextpp_512.ckpt` / 2,532,283,010 |

Eight distinct TAP checkpoints total **7,307,691,025 bytes**. Each current checkpoint matches its registered SHA-256. TAPNet source commit: `c2cbab81cc06092b5f05bfe2da7bfec54e2079c9`. Its Git-less working source copy matches all 98 tracked files in the verified clean clone; record this file parity separately from Git HEAD verification. Supply the exact worker source matching the main application snapshot.

There are ten local manifest registrations but not ten release backends. The legacy `tapir/manifest.json` points to BootsTAPIR; preserve/test supported aliases using the actual resolver and avoid labelling that checkpoint TAPIR offline. Portable registration paths must resolve inside the package, with distinct 256/512 selections.

**CoTracker3:** a ninth unique local checkpoint and `cotracker 3.0` exist in the development environment. Its separate CC BY-NC 4.0 terms differ from the TAPNet Apache scope. Preserve the previous public TAP-pack exclusion and explicitly identify it as outside the proposed release until separately approved; do not copy the whole Torch environment and accidentally include it. Its presence is fully recorded in the inventory. SpatialTrackerV2 is experimental and has no qualified local registration; do not advertise it as bundled/ready. These distinctions do not reduce the eight-configuration full TAP scope.

Existing September runtime packs are staging references, not freshly qualified November binaries. Reuse only after source/dependency/checkpoint parity, applicable terms and all configuration smoke tests pass. Do not run old integration scripts unchanged: retained `integrate_gpu_package.py` references retired documentation/evidence paths and an old no-study-data README.

## 5. Proposed package layout and launch contract

```text
IMUlyzer-1.0.0/
  IMUlyzer.exe                 # reviewed recipient launcher
  app/                        # executable, bundled libraries and config
  neural/
    profiles/torch/           # self-contained Python/native runtime
    profiles/jax/             # separate self-contained Python/native runtime
    worker_source/            # source matching this app build
    tapnet/                   # pinned upstream source and notices
    runtimes/                 # portable manifests, eight configurations
    checkpoints/              # all eight approved checkpoints
  measurments/
    csv/                      # 22 CSVs + coordinate workbook
    video/Public/             # authoritative current E1/E2/E3 MOVs
    video/                    # contains the Public/ MOV directory
    3D models/                # approved holder CAD
  outputs/.../video_audit/    # only four exact legacy support files, if approved
  study/
    Public-reference.imusession.zip
    INPUT_MANIFEST.json
    RESULTS_INDEX.json
  results/                    # readable current export, including Article/
  source/                     # matching app source ZIP + component source materials
  terms/                      # project/component/data licences and recipient terms
  docs/                       # quick start, guide, reproduction and build instructions
  RELEASE_MANIFEST.json
  SHA256SUMS.txt
  RELEASE_NOTES.md
```

This is a target contract; it records the original assembler and launcher requirements. Retain the existing application's inner executable name where required by the launcher. Pass `--repo-root` explicitly to the package root. Resolve configuration through the packaged app's supported path mechanism; prove all references after relocation rather than relying on the developer current directory.

The launcher must set `CERVICAL_IMU_NEURAL_RUNTIME_ROOT` to the package's runtime directory and an isolated writable `CERVICAL_IMU_SESSION_ROOT` for this distribution. Seed/import the reference Public into that library once through supported session operations; never inherit a developer's last-session preference or overwrite an existing user's work. Keep a pristine reference archive for reset/comparison. Put transient caches and terms receipts in documented user-writable locations. No admin, separately installed Python, developer checkout, network model download or local source cache should be needed to open the saved results.

Use normal session import/relink/registration mechanisms in staging to make data and runtime references portable. Verify semantic result/checkpoint identities before and after. **Do not perform global string replacement inside signed/hashed JSON or ZIP archives.** The export receipt has an empty run-id field, so figure specifications and source identities must establish export provenance; a directory label alone is insufficient.

Retain the recipient terms flow: review applicable bundled-runtime terms, enable on acceptance, or open saved results without that runtime on decline. Do not bypass or pre-accept vendor terms. Neural runtimes remain included in the full download. Compatible NVIDIA hardware/driver is a host prerequisite for CUDA modes; confirm the actual supported GPUs/driver range on the release build. Do not claim universal GPU support or bundle an unreviewed graphics driver. JAX-online CPU and saved-result viewing have distinct acceptance targets.

## 6. Archive and hosting plan

Produce a standard ZIP/ZIP64 with Deflate or Store entries and an independent SHA-256 manifest. Verify ZIP CRCs, extraction in Windows Explorer and an independent extractor, long/Unicode paths and re-open after relocation. Avoid unsupported ZIP compression/encryption features. Do not overwrite previous exports or archives.

Both TAPNext++ checkpoints individually exceed 2 GiB. GitHub requires each release asset to be under 2 GiB; the complete package therefore cannot be assumed uploadable as one GitHub asset. Proposed delivery: the complete ZIP on the archival record when its measured size fits the quota, with optional GitHub byte-split parts of at most **1,800,000,000 bytes**, all mandatory, plus a reviewed reassembly/checksum helper. Reassembly must verify ordered parts and the whole ZIP before extraction. This helper and the final split archives are **not yet built**. A single complete archive and reassembled archive must be byte-identical.

Zenodo's documented default is 50 GB total and 100 files per record; compare the actual finished payload with the then-current quota before deposit. Include matching source and required third-party source in the archival payload, and explicitly upload/verify release assets; do not assume source-repository archival alone captures portable binaries, inputs or runtime checkpoints. No upload, DOI reservation, release tag or repository publication is authorized by this preparation step.

## 7. Assembly and acceptance sequence

1. **Freeze selection:** approve source commit, dependency locks, dataset permissions/privacy, Public identity, figure set/style, Methods and Timing parents. Refresh the source snapshot after final figure/source changes. Record source-to-worker/launcher parity.
2. **Generate allowlists:** exact source/input/snapshot/checkpoint/component files and expected hashes. Review all internal and nested archives for secrets, identifying metadata and developer paths. Current audit files contain absolute machine paths and are internal evidence, not public assets.
3. **Build isolated:** construct curated app and two worker profiles from approved artifacts; capture compiler/interpreter/native provenance. Run targeted/full appropriate tests and produce component notices/source materials. Do not copy unreviewed site-packages wholesale.
4. **Assemble staged copy:** copy approved study inputs/results, import/relink Public, seed isolated preferences/library, create readable exports using the saved receipt and per-figure provenance. No Processing, tracking or Methods runs are triggered during assembly.
5. **Verify static package:** no missing/extraneous allowlist files, all hashes/CRC pass, no path escapes, distinct model variants resolve, source/executable versions agree, licences/source materials cover shipped components. Reference identities and numeric result payloads unchanged.
6. **Test development-machine package:** fresh launch; terms accept/decline paths; all seven tabs; every E1/E2/E3 video and 3D sidecar; current RUN; 616-record parameter study; 22-trial Timing; all 41 current figures; 18+12 Article TIFFs and associated data/specifications. Check the known deferred Video selector after restart. Inspect typography/encoding and final Series labels during figure polishing.
7. **Test clean Windows:** machine/VM without developer checkout, Python or model caches; relocation to a path with spaces/Unicode; all saved results available without automatic rerun. Confirm no network fetch is needed. Record OS, GPU, driver, RAM/VRAM, disk use and start/load times. Establish supported and unsupported hardware from actual tests.
8. **Test execution separately:** in disposable copies, run each of the eight neural configurations on a bounded synthetic fixture, then the agreed study reproduction checks. Verify native workers, corrections and exported artifacts against declared tolerances and provenance. CPU viewing, CUDA execution and scientific reproducibility are separate results. Preserve reference data and sessions.
9. **Seal locally:** generate final release manifest, checksums, input/results index, SBOM, release notes, source archive and downloadable package(s). Verify extracted-file parity and confirm no unapproved files. Update citation version/date only to actual release metadata.
10. **Publish later:** only after explicit approval, create/configure repository and release, upload approved assets, archive exact payload, verify DOI and citation links and checksums. Recheck service limits then.

Any failed gate leaves a new build unapproved; do not substitute an older result, omit a required runtime or call an inventory a clean-machine qualification. Package accessibility and passing numerical checks do not establish anatomical or clinical accuracy.

## 8. References and supporting records

- Internal inventory: `local app/artifacts/full-packaging-inventory-20261101/REPORT.md`, exact JSON/CSV inventories and proposed file plan. These are maintained outside the public source archive.
- Source export procedure: [PUBLIC_SOURCE.md](PUBLIC_SOURCE.md).
- [GitHub release assets and size limits](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases).
- [Zenodo file limits](https://help.zenodo.org/docs/deposit/manage-files/) and [deposit workflow](https://help.zenodo.org/docs/deposit/).
- [Pinned TAPNet licence](https://github.com/google-deepmind/tapnet/blob/c2cbab81cc06092b5f05bfe2da7bfec54e2079c9/LICENSE).
- [Pinned CoTracker licence](https://raw.githubusercontent.com/facebookresearch/co-tracker/82e02e8029753ad4ef13cf06be7f4fc5facdda4d/LICENSE.md).

Service documentation was checked on 1 November 2026. Installed component declarations and retained licence evidence require final build-specific review.
