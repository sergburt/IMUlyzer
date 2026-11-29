# Full package assembly and verification

This internal procedure builds a disposable staging build without changing the
working Public library, inputs or scientific results. It does not publish or
perform an automatic scientific rerun. Final release freeze and clean-Windows
qualification are separate steps.

1. Refresh and review the exact source/result/input/runtime selection in the
   packaging inventory. The assembler rejects a changed Public head or payload.
2. Build the application with `build_windows_bundle.ps1`, specifying the isolated
   application interpreter and packaging tools from `ISOLATED_BUILD_ENVIRONMENTS.md`.
   Keep the environment, FFmpeg and Apache/Qt guards enabled.
3. Run `scripts/prepare_full_package.py prepare --output NEW_PACKAGE --evidence AUDIT
   --inventory INVENTORY --build-envs ISOLATED_BUILD --approved-figures FINAL
   --article-export ARTICLE_EXPORT --parameter-results RUN_PARAMETER_FOLDER`.
   FINAL contains the ten signed main TIFFs. ARTICLE_EXPORT is the directory
   containing the pinned November 28 Article manifest, figures and measurements.
   RUN_PARAMETER_FOLDER contains the matching 27 native setting files and receipts.
   The release pins are in `release/article-artwork-1.0.0.json`. Earlier export
   receipts are preserved under `results/Saved-export/`. Use a new, short, writable
   path with at least 35 GB free; create only its parent first. It copies the
   explicit 36 input/support files, the pinned article-used Public snapshot, approved manuscript files,
   eight approved TAP checkpoints and independently embedded Python worker
   profiles. All seed/checkpoint/source file hashes are checked. Local venvs are
   not copied as interpreters.
4. Run `scripts/prepare_full_package.py finish --output PACKAGE --evidence AUDIT
   --bundle BUILD/dist/CervicalIMULab --pdf-sources PDF_SOURCES`. Supply the original
   PyPI source archives for pypdf 7.1.1 and pypdfium2 5.15.2 in PDF_SOURCES.
   Their published SHA-256 digests are pinned in the assembler. This integrates the new executable,
   current worker source, recipient terms, licence/source materials, native
   launcher and a matching history-free editable source export/ZIP.
5. Run `scripts/check_full_package_runtimes.py --root PACKAGE --output WORKER_CHECKS`
   on the intended hardware. Run `scripts/verify_full_package.py --root PACKAGE --evidence NEW_CHECK_DIR
   --inventory INVENTORY --deep --seal --runtime-evidence WORKER_CHECKS/result.json`
   with the isolated application Python.
   This verifies persistence APIs, RUN/Methods/Timing/Analysis source identity,
   all three tracking catalogues and shared bindings, checkpoints through the
   real runtime resolver, the names and SHA-256 of all ten main and twelve
   supplementary TIFFs, the native parameter trajectories, source
   parity, archive CRCs and preservation of original result/input hashes.
6. Test the executable's supported `--validate-release` diagnostic into a new
   external directory. Test each standalone worker from a restricted PATH and
   record native library origins. Move only this staged build to a new
   path with spaces and repeat resolution/startup checks. Store test outputs
   outside the sealed payload. Verify its full manifest after relocation.

To prepare the local 1.0.0 input manifest and matching editable-source snapshot
before the build, run `scripts/prepare_release_manifest.py` with the same
five input directories and a new `--output` outside the maintained app.
It records the build inputs and any dependency differences that require attention
before executable qualification. It does not build or publish the portable.

The normal entry point is `IMUlyzer.exe`, which supplies the package repository,
working directory, session library and worker root explicitly. It preserves an
existing packaged library rather than reimporting over it. The pristine portable
reference archive is in `study/`. Recipient terms are unchecked by default;
declining opens saved results without neural workers. A test must not create a
recipient acceptance receipt merely to bypass that dialog.

The generated session changes only known mutable file locators to relative paths,
and updates its integrity manifest. It preserves hashed synchronization records,
model manifests, historical runtime identities and numerical archives. Every
edit is listed in `session-relocation.json`; the original library stays untouched.
Historical developer paths remain in immutable provenance. This internal test
is not final outgoing privacy clearance; do not erase provenance with global
search-and-replace.

The assembly includes all eight approved TAP configurations, not CoTracker3 or
SpatialTrackerV2. GPU drivers remain host prerequisites. Synthetic worker checks
and saved-result loading do not prove full study reproduction, compatibility on
a clean Windows PC, or scientific/clinical validity. A final outgoing native
inventory, source/rights review, source/results freeze, downloadable archive
extraction tests and publication approval are separate checks for each new build.
