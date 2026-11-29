"""Export an explicit, reviewed source allowlist into a new history-free directory.

Never exports datasets, results, binary runtimes or the development Git history.
Those are separate components of the full IMUlyzer release.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def safe_relative(value: str) -> Path:
    path = PurePosixPath(value)
    if not value or path.is_absolute() or any(p in ('..', '.', '.git') for p in path.parts) or ':' in value or '\\' in value:
        raise ValueError(f'Unsafe source path: {value!r}')
    return Path(*path.parts)


def export(source: Path, destination: Path, policy_path: Path) -> dict:
    source, destination = source.resolve(), destination.resolve()
    if destination.exists():
        raise ValueError('Destination must not exist; choose a new directory')
    if source == destination or source.is_relative_to(destination) or destination.is_relative_to(source):
        raise ValueError('Destination must be outside the maintained application tree')
    policy = json.loads(policy_path.read_text(encoding='utf-8'))
    pending, outputs = [], set()
    for item in policy['files']:
        relative, target = safe_relative(item['source']), safe_relative(item['target'])
        path = source / relative
        key = target.as_posix().casefold()
        if key in outputs or key == 'source_manifest.json':
            raise ValueError(f'Duplicate or reserved target: {target}')
        outputs.add(key)
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(source):
            raise ValueError(f'Missing or linked source: {relative}')
        data = path.read_bytes()
        approved_png = item.get('approved_png_sha256')
        if approved_png is not None:
            if (relative.suffix.lower() != '.png' or not data.startswith(b'\x89PNG\r\n\x1a\n')
                    or len(data) > 2_000_000 or digest(data) != approved_png):
                raise ValueError(f'Approved illustration differs: {relative}')
        else:
            if b'\0' in data or len(data) > 2_000_000:
                raise ValueError(f'Unexpected binary/large source: {relative}')
            data.decode('utf-8-sig')
        pending.append((path, target, data))
    # New application code cannot silently be omitted by an old exact-file list.
    actual = {p.relative_to(source).as_posix() for p in (source / 'src').rglob('*')
              if p.is_file() and '__pycache__' not in p.parts}
    selected = {i['source'] for i in policy['files'] if i['source'].startswith('src/')}
    if actual != selected:
        raise ValueError(f'Update reviewed allowlist for changed source inventory: {sorted(actual ^ selected)}')
    def git(*args):
        return subprocess.check_output(['git', '-C', str(source), *args], text=True, encoding='utf-8').strip()
    parent_commit = git('rev-parse', 'HEAD')
    # Individual hashes identify working files even when the private checkout is dirty.
    records = [{'path': target.as_posix(), 'source_path': path.relative_to(source).as_posix(),
                'size': len(data), 'sha256': digest(data)} for path, target, data in pending]
    manifest = {'schema': 1, 'status': 'local source export awaiting verification',
                'version': '1.0.0', 'private_development_commit': parent_commit,
                'identity_basis': 'per-file working-tree hashes; no claim of a clean parent checkout',
                'public_release_authorized': False,
                'policy_sha256': digest(policy_path.read_bytes()), 'files': records}
    destination.mkdir(parents=True)
    for path, target, data in pending:
        if path.read_bytes() != data:
            raise RuntimeError(f'Source changed during export: {path.name}')
        out = destination / target
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
    (destination / 'SOURCE_MANIFEST.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    for record in records:
        assert digest((destination / record['path']).read_bytes()) == record['sha256']
    return {'files': len(records), 'bytes': sum(r['size'] for r in records), 'parent_commit': parent_commit}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--destination', required=True, type=Path)
    parser.add_argument('--policy', required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(export(args.source, args.destination, args.policy), indent=2))
