"""Assemble a newly built diagnostic-only candidate, preserving earlier evidence."""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from assemble_release_evidence import assemble
from audit_pyinstaller_modules import audit
from collect_third_party import NATIVE_SUFFIXES, collect, digest
from inspect_source_packages import inspect


def run(previous, build):
    previous, build = Path(previous).resolve(), Path(build).resolve()
    bundle = build / 'dist/CervicalIMULab'
    if (bundle / 'licensing').exists() or (build / 'final-build-module-audit').exists():
        raise ValueError('Use a fresh built candidate, without prior licensing assembly')
    baseline = json.loads((previous / 'assembled-delivery-manifest.json').read_text())
    native = {row['path']: row for row in baseline['files']
              if Path(row['path']).suffix.lower() in NATIVE_SUFFIXES}
    current = {p.relative_to(bundle).as_posix(): p for p in bundle.rglob('*')
               if p.is_file() and p.suffix.lower() in NATIVE_SUFFIXES}
    if set(native) != set(current):
        raise ValueError('Native component set changed; review before reusing evidence')
    changed = [name for name, path in current.items() if digest(path) != native[name]['sha256']]
    if changed != ['CervicalIMULab.exe']:
        raise ValueError(f'Expected diagnostic-only executable change, got {changed}')
    modules = audit(build / 'build/CervicalIMULab/Analysis-00.toc', build / 'final-build-module-audit')
    if modules['unresolved_entries']:
        raise ValueError('New build has unresolved module ownership')
    old_modules = json.loads((previous / 'final-build-module-audit/build-module-inventory.json').read_text())
    def component_id(row):
        return row['name'], row['version']
    if ({component_id(x) for x in modules['components']}
            != {component_id(x) for x in old_modules['components']}):
        raise ValueError('Build distribution set changed; review before reusing sources')
    collect(bundle / 'licensing', bundle_root=bundle, probe_video=True)
    for name in ('sources', 'legal-reference-cache', 'non-neural-review'):
        shutil.copytree(previous / name, build / name)
    import certifi

    inspect(build / 'sources', build / 'final-source-review', Path(certifi.__file__).parent,
            previous / 'final-source-review')
    assemble(build, bundle)
    comparison = {
        'status': 'Diagnostic candidate assembled; not release approval',
        'baseline_manifest_sha256': digest(previous / 'assembled-delivery-manifest.json'),
        'native_files': len(native), 'unchanged_native_files': len(native) - len(changed),
        'changed_native_files': changed,
        'source_review': 'Inherited exact source/notice records; assembly revalidates their hashes',
        'build_distributions': len(modules['components']),
        'unresolved_build_entries': len(modules['unresolved_entries']),
    }
    (build / 'rebuild-comparison.json').write_text(json.dumps(comparison, indent=2) + '\n')
    print(json.dumps(comparison, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous', type=Path, required=True)
    parser.add_argument('--build', type=Path, required=True)
    args = parser.parse_args()
    run(args.previous, args.build)
