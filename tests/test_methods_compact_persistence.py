"""Save/restore regression coverage without rerunning scientific estimators."""

import json
from dataclasses import replace
from zipfile import ZipFile

import numpy as np
import pytest
from test_imu_comparison_runner_bundle import _Adapter, _inventory, _manifest

from cervical_imu_lab.estimation.comparison_runner import (
    AttemptOutput,
    OfflineComparisonRunner,
    comparison_result_identity_sha256,
)
from cervical_imu_lab.estimation.comparison_specs import EvidenceDigest, EvidenceSnapshot, canonical_sha256
from cervical_imu_lab.persistence import comparison_compact as compact
from cervical_imu_lab.persistence.comparison_bundle import load_comparison_bundle
from cervical_imu_lab.persistence.methods_recovery import load_recovered_results, register_recovered_result
from cervical_imu_lab.services.comparison_registry import comparison_execution_key


def result_fixture():
    snapshot = EvidenceSnapshot("unicode", '{"schema":"test.v1","text":"Rīga θ","nested":{"x":[1,2]}}')
    manifest = replace(
        _manifest(),
        evidence_snapshots=(snapshot,),
        sources=(*_manifest().sources, EvidenceDigest(snapshot.name, snapshot.sha256)),
    )
    return OfflineComparisonRunner(_Adapter()).run(manifest, _inventory(manifest))


def test_manifest_stream_is_byte_identical_and_replace_invalidates_digest():
    result = result_fixture()
    manifest = result.manifest
    assert manifest.manifest_sha256 == canonical_sha256(manifest.to_dict(include_identity=False))
    changed = replace(manifest, evidence_snapshots=())
    assert changed.manifest_sha256 != manifest.manifest_sha256


def test_cached_receipt_never_rehashes_outputs(monkeypatch):
    result = result_fixture()
    key = comparison_execution_key(result)

    def forbidden(_self):
        raise AssertionError("UI state capture rehashed immutable outputs")

    monkeypatch.setattr(AttemptOutput, "output_sha256", property(forbidden))
    for _ in range(100):
        assert comparison_execution_key(result) == key
    assert comparison_result_identity_sha256(result)


def test_arrays_are_owned_and_cannot_be_made_writable():
    data = np.arange(10.0)
    output = AttemptOutput({"x": data})
    original = output.output_sha256
    data[:] = 7
    assert output.output_sha256 == original
    with pytest.raises(ValueError):
        output.arrays["x"].setflags(write=True)
    with pytest.raises(TypeError):
        output.arrays["x"].shape = (2, 5)
    with pytest.raises(TypeError):
        output.arrays["x"].resize((2, 5))
    assert replace(output, arrays={"x": data}).output_sha256 != original


def test_compact_roundtrip_exact_receipts_and_reuse_without_serialization(tmp_path, monkeypatch):
    result = result_fixture()
    path = compact.export_compact_bundle(result, tmp_path / "first.imucmp")
    restored = load_comparison_bundle(path)
    assert comparison_execution_key(restored) == comparison_execution_key(result)
    assert restored.manifest.to_dict() == result.manifest.to_dict()
    for before, after in zip(result.records, restored.records, strict=True):
        assert before.output.output_sha256 == after.output.output_sha256
        np.testing.assert_array_equal(
            before.output.arrays["external_angle_deg"], after.output.arrays["external_angle_deg"]
        )

    def forbidden(*args):
        raise AssertionError("Unchanged result was serialized again")

    monkeypatch.setattr(compact, "export_rescue", forbidden)
    second = compact.export_compact_bundle(restored, tmp_path / "second.imucmp")
    assert second.read_bytes() == path.read_bytes()


def test_compact_detects_corruption_and_unsafe_members(tmp_path):
    path = compact.export_compact_bundle(result_fixture(), tmp_path / "good.imucmp")
    for member, content in [("../escape", b"bad"), ("header.json", b"{}")]:
        bad = tmp_path / ("unsafe.imucmp" if member.startswith("..") else "corrupt.imucmp")
        with ZipFile(path) as source, ZipFile(bad, "w") as target:
            for name in source.namelist():
                target.writestr(name, content if name == member else source.read(name))
            if member not in source.namelist():
                target.writestr(member, content)
        with pytest.raises(ValueError):
            load_comparison_bundle(bad)


def test_session_scoped_recovery_and_manifest_reference(tmp_path):
    from cervical_imu_lab.ui.session_bindings import capture_comparison_manifest, restore_comparison_manifest

    session = tmp_path / "session-one"
    snapshot = session / "snapshots" / "00000072"
    snapshot.mkdir(parents=True)
    (session / "session.json").write_text(json.dumps({"session_id": session.name}))
    result = result_fixture()
    key = comparison_execution_key(result)
    register_recovered_result(session, result)
    restored = load_recovered_results(snapshot)
    assert list(restored) == [key]
    assert load_recovered_results(snapshot, restored) == {}
    assert load_recovered_results(tmp_path / "other" / "snapshots" / "00000001") == {}
    descriptor = capture_comparison_manifest(result.manifest, {key: result}, tmp_path)
    assert descriptor == {"result": key}
    assert restore_comparison_manifest(descriptor, restored, tmp_path) is restored[key].manifest


def test_draft_manifest_artifact_restores_exactly(tmp_path):
    from cervical_imu_lab.ui.session_bindings import capture_comparison_manifest, restore_comparison_manifest

    manifest = result_fixture().manifest
    descriptor = capture_comparison_manifest(manifest, {}, tmp_path)
    assert descriptor == {"artifact": "workspace/comparison_draft.json"}
    assert restore_comparison_manifest(descriptor, {}, tmp_path).manifest_sha256 == manifest.manifest_sha256


def test_changed_receipt_does_not_reuse_previous_bundle(tmp_path, monkeypatch):
    result = result_fixture()
    compact.export_compact_bundle(result, tmp_path / "old.imucmp")
    changed = replace(result, runtime_seconds=result.runtime_seconds + 1)
    assert changed._bundle_source is None and changed._execution_digest is None
    compact.export_compact_bundle(changed, tmp_path / "new.imucmp")
    assert comparison_execution_key(
        load_comparison_bundle(tmp_path / "new.imucmp")
    ) != comparison_execution_key(result)


def test_recovered_result_appears_after_session_reopen_and_is_saved_normally(qtbot, tmp_path, monkeypatch):
    from session_hydration_helpers import hydrate_saved_views
    from test_analysis_workspace import source
    from test_methods_parent_run import execute

    from cervical_imu_lab.services import DemoWorkbenchAdapter
    from cervical_imu_lab.ui.workbench import WorkbenchWindow

    window = WorkbenchWindow(
        DemoWorkbenchAdapter(), tmp_path, session_root=tmp_path / "library", restore_session=False
    )
    qtbot.addWidget(window)
    window.sessions.can_close = lambda: True
    window.sessions.can_leave = lambda: True
    window.sessions.timer.stop()
    window.sessions.recovery_timer.stop()
    try:
        assert window.sessions.new("Recovered Methods", "imu")
        parent = source.__wrapped__()
        window.ledger.commit(parent)
        window.analysis_workspace.register_result(parent, select=True)
        result = execute(window.imu_comparison_tab.current_parent_run())
        key = comparison_execution_key(result)
        assert window.sessions.save()
        session_id = window.sessions.record["session_id"]
        register_recovered_result(tmp_path / "library" / "items" / session_id, result)

        def forbidden(*_args, **_kwargs):
            raise AssertionError("Recovery attempted an estimator run or repeated serialization")

        monkeypatch.setattr(OfflineComparisonRunner, "run", forbidden)
        monkeypatch.setattr(compact, "export_rescue", forbidden)
        assert window.sessions.open(session_id)
        hydrate_saved_views(window, qtbot, "methods")
        tab = window.imu_comparison_tab
        assert tab.executed_result_combo.findData(key) >= 0, json.dumps(
            {
                "registry": list(window._session_comparison_results),
                "parent": tab.current_parent_run(),
                "expected_parent": result.manifest.parent_run,
                "root": str(window.sessions._snapshot_dir),
                "available": list(tab._available_results),
                "deferred_root": str(window._deferred_workspace.root),
            },
            default=str,
        )
        assert key in window._session_comparison_results
        tab.executed_result_combo.setCurrentIndex(tab.executed_result_combo.findData(key))
        assert comparison_execution_key(tab._result) == key
        assert window.sessions.save()
        assert window.sessions.save()  # Rebound source survives capture-directory removal.
        payload, root, _ = window.sessions.store.load_snapshot(session_id)
        assert any(row["id"] == key for row in payload["comparisons"])
        cached = window._session_comparison_results[key]._bundle_source
        assert cached is not None and str(root) in cached[0]
    finally:
        window.close()
