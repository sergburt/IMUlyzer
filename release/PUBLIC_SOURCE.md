# Public-source generation

The normal application is the only maintained codebase. The public source tree is
a generated release snapshot, never an independently edited application copy.

1. Review `release/public-source-allowlist.json`. It enumerates exact outgoing
   source paths and destination names. Any added application file requires review.
2. Run `scripts/export_public_source.py` with `--source` pointing to the normal app,
   `--policy` to that allowlist and `--destination` to a new directory outside it.
3. Inspect the output and `SOURCE_MANIFEST.json`; scan all outgoing text for secrets,
   personal/development paths and unexpected research content. Verify hashes and
   run source-only collection, focused regression checks and demo startup.
4. Initialize a fresh local Git repository only after verification. Never copy the
   development `.git` directory or import its history. Do not configure a remote or
   upload until the publication step is approved.
5. Regenerate after subsequent source/figure-code changes; repeat the review and
   record the new identity. Build the final full portable from that same baseline.

The selected source includes the complete `src` tree, test source, configuration
schema, selected reusable packaging/runtime tools, original user/architecture
documentation, licence and notices. It excludes the study-specific trial manifest,
measurements, sessions/results, manuscript drafts, one-off data-migration/experiment
scripts, internal audit reports, generated caches, vendor binaries/checkpoints and
Git history. Exclusions from the code repository do not remove those approved data
and runtime components from the full portable release.

Source README, BUILDING and Git ignore templates live in `release/public-source/`.
The normal app's `CITATION.cff` and `.github/ISSUE_TEMPLATE/` are also explicitly
exported to the public repository root. The README is the GitHub-facing template;
keep its source instructions consistent with the normal app's user guide.
`release/public-source/REPOSITORY_DESCRIPTION.txt` supplies the GitHub
description. GitHub repository visibility is managed separately.
Before a release, update citation metadata with the approved URL, release date
and assigned DOI; do not replace missing values with invented identifiers.
Keep generic build/launcher changes in the normal app; do not edit generated copies.
Historical full-runtime launcher/assembly sources were recovered byte-for-byte from
the preserved retired package recipes. Their current-build qualification is deferred.
