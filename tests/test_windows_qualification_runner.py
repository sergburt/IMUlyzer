"""No actual executable is launched: exercise the standalone verifier's gates."""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

POWERSHELL = shutil.which('pwsh.exe') or shutil.which('powershell.exe')
pytestmark = pytest.mark.skipif(not POWERSHELL, reason='Windows PowerShell required')
SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/qualify_portable_windows.ps1'


def invoke(tmp_path, *, entries=None, extra=False, wrong_hash=False, output_in_bundle=False):
    bundle = tmp_path / 'candidate with spaces'
    bundle.mkdir()
    data = b'fixture, not an executable'
    (bundle / 'fixture.txt').write_bytes(data)
    if extra:
        (bundle / 'unexpected.txt').write_bytes(b'extra')
    if entries is None:
        entries = [{'path': 'fixture.txt', 'size': len(data),
                    'sha256': hashlib.sha256(data).hexdigest()}]
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'files': entries}), encoding='utf-8')
    checksum = '0' * 64 if wrong_hash else hashlib.sha256(manifest.read_bytes()).hexdigest()
    output = (bundle if output_in_bundle else tmp_path) / 'new output'
    result = subprocess.run(
        [POWERSHELL, '-NoProfile', '-NonInteractive', '-File', str(SCRIPT),
         '-Bundle', str(bundle), '-Manifest', str(manifest), '-ManifestSha256', checksum,
         '-Output', str(output), '-VerifyOnly'],
        capture_output=True, text=True, timeout=30,
    )
    return result, output


def test_verified_fixture_does_not_claim_smoke_or_clean_machine(tmp_path):
    result, output = invoke(tmp_path)
    assert result.returncode == 0, result.stderr
    report = json.loads((output / 'qualification.json').read_text(encoding='utf-8-sig'))
    assert report['integrity_before'] and report['integrity_after']
    assert not report['smoke_executed']
    assert report['status'] == 'INTEGRITY PASS - smoke not requested'
    assert report['clean_machine_qualification'].startswith('NOT ESTABLISHED')
    assert report['release_clearance'] == 'NOT ESTABLISHED'


@pytest.mark.parametrize(('options', 'message'), [
    ({'wrong_hash': True}, 'Assembly manifest hash mismatch'),
    ({'extra': True}, 'Candidate file count differs'),
    ({'output_in_bundle': True}, 'Output must be outside'),
    ({'entries': []}, 'Empty manifest'),
    ({'entries': [{'path': '../escaped.txt', 'size': 1, 'sha256': '0' * 64}]}, 'Manifest path escaped'),
    ({'entries': [{'path': 'fixture.txt', 'size': 25, 'sha256': '0' * 64}]}, 'Candidate content mismatch'),
    ({'entries': [{'path': 'fixture.txt', 'size': 25, 'sha256': '0' * 64}] * 2}, 'Duplicate manifest path'),
])
def test_invalid_candidate_refused_before_launch_or_output(tmp_path, options, message):
    result, output = invoke(tmp_path, **options)
    assert result.returncode != 0
    assert message in result.stderr
    assert not output.exists()
