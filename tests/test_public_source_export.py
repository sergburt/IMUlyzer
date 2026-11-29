"""Fail-closed source export and byte identity; no real data or app UI."""
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('public_source_export', Path(__file__).parents[1] / 'scripts/export_public_source.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.mark.parametrize('value', ['../secret', '/absolute', 'C:/secret', '.git/config', 'a\\b'])
def test_paths_rejected(value):
    with pytest.raises(ValueError):
        module.safe_relative(value)


def test_unknown_application_file_blocks_export(tmp_path):
    source = tmp_path / 'source'
    (source / 'src').mkdir(parents=True)
    (source / 'src/new.py').write_text('x = 1\n', encoding='utf-8')
    policy = tmp_path / 'policy.json'
    policy.write_text(json.dumps({'files': []}), encoding='utf-8')
    with pytest.raises(ValueError, match='changed source inventory'):
        module.export(source, tmp_path / 'out', policy)
    assert not (tmp_path / 'out').exists()


def test_export_preserves_bytes_without_history(tmp_path, monkeypatch):
    source = tmp_path / 'source'
    (source / 'src').mkdir(parents=True)
    raw = '# Unicode: α\r\nx = 1\r\n'.encode('utf-8')
    (source / 'src/main.py').write_bytes(raw)
    (source / '.git').mkdir()
    (source / '.git/private').write_text('not exported')
    policy = tmp_path / 'policy.json'
    policy.write_text(json.dumps({'files': [{'source':'src/main.py','target':'src/main.py'}]}), encoding='utf-8')
    monkeypatch.setattr(module.subprocess, 'check_output', lambda *a, **k: 'a' * 40)
    destination = tmp_path / 'out'
    module.export(source, destination, policy)
    assert (destination / 'src/main.py').read_bytes() == raw
    assert not (destination / '.git').exists()
    with pytest.raises(ValueError, match='must not exist'):
        module.export(source, destination, policy)


def test_approved_illustration_requires_exact_hash(tmp_path, monkeypatch):
    source = tmp_path / 'source'
    (source / 'src').mkdir(parents=True)
    data = b'\x89PNG\r\n\x1a\n\0fixture'
    (source / 'src/example.png').write_bytes(data)
    policy = tmp_path / 'policy.json'
    entry = {'source': 'src/example.png', 'target': 'src/example.png',
             'approved_png_sha256': module.digest(data)}
    policy.write_text(json.dumps({'files': [entry]}), encoding='utf-8')
    monkeypatch.setattr(module.subprocess, 'check_output', lambda *a, **k: 'a' * 40)
    module.export(source, tmp_path / 'out', policy)
    assert (tmp_path / 'out/src/example.png').read_bytes() == data
    (source / 'src/example.png').write_bytes(data + b'changed')
    with pytest.raises(ValueError, match='illustration differs'):
        module.export(source, tmp_path / 'changed', policy)
    assert not (tmp_path / 'changed').exists()
