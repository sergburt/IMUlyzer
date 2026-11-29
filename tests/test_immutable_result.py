from __future__ import annotations

import gc
import weakref
from concurrent.futures import CancelledError, ThreadPoolExecutor
from dataclasses import dataclass, replace
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
from test_run_result_bundle import _result

from cervical_imu_lab.persistence import session_history as history
from cervical_imu_lab.persistence.tracking_bundle import load_tracking_bundle, save_tracking_bundle
from cervical_imu_lab.services import immutable_result as immutable
from cervical_imu_lab.services import session_verification as verification
from cervical_imu_lab.services.analysis_selection import make_analysis_specification, project_result
from cervical_imu_lab.services.estimator_branches import iter_estimator_branches, pack_estimator_branches
from cervical_imu_lab.services.preview_snapshot import PreviewCache, source_stamp
from cervical_imu_lab.services.run_result_bundle import run_result_semantic_sha256
from cervical_imu_lab.services.scientific_figures import _result_sha256


def test_sealed_run_detaches_aliases_and_protects_arrays_metadata_and_nested_values():
    original = _result()
    sealed = immutable.seal_result(original)
    before = sealed.positions.copy()
    original.positions[:] = -700
    original.context["review"]["status"] = "mutated source"
    np.testing.assert_equal(sealed.positions, before)
    assert sealed.context["review"]["status"] != "mutated source"
    with pytest.raises(TypeError):
        sealed.context["review"]["status"] = "changed"
    for array in (sealed.positions, sealed.positions[:1], sealed.positions.reshape(-1)):
        with pytest.raises((ValueError, TypeError)):
            array.setflags(write=True)
        with pytest.raises((ValueError, TypeError)):
            array.shape = (array.size,)
        with pytest.raises((ValueError, TypeError)):
            array.dtype = np.uint8
        with pytest.raises((ValueError, TypeError)):
            array.flat[0] = 100
        # NumPy can expose an ordinary view, but its immutable bytes remain
        # read-only and reshaping that view cannot alter the registered object.
        view = np.asarray(array)
        with pytest.raises(ValueError):
            view.setflags(write=True)
    assert immutable.seal_result(sealed) is sealed
    assert not immutable.is_sealed_result(replace(sealed))
    assert not sealed.positions.flags.writeable
    assert sealed.positions.copy().flags.writeable


@pytest.mark.parametrize("order", ["C", "F"])
def test_sealing_preserves_both_scientific_identities_storage_order_and_legacy_codec(tmp_path, order):
    original = replace(_result(), positions=np.array(_result().positions, order=order),
                       context={"rows": [[1, 2, float("nan")], [3, 4, float("inf")]]})
    identities = run_result_semantic_sha256(original), _result_sha256(original)
    sealed = immutable.seal_result(original)
    assert sealed.positions.flags.f_contiguous == original.positions.flags.f_contiguous
    assert (run_result_semantic_sha256(sealed), _result_sha256(sealed)) == identities
    path = tmp_path / "legacy.zip"
    save_tracking_bundle(sealed, path)
    decoded = load_tracking_bundle(path)
    assert (run_result_semantic_sha256(decoded), _result_sha256(decoded)) == identities
    graph = tmp_path / "graph.zip"
    save_tracking_bundle({"runs": {original.run_id: original}}, graph)
    assert immutable.is_sealed_result(history.load_session_graph(graph)["runs"][original.run_id])


def test_mutable_custom_and_cyclic_values_fail_closed():
    @dataclass
    class Custom:
        items: list

    class CustomMapping(dict):
        pass

    class CustomScalar(np.float64):
        pass

    cyclic = []
    cyclic.append(cyclic)
    for value in (Custom([]), CustomMapping(a=[]), CustomScalar(1), object(),
                  np.array([object()]), np.array([1], dtype=np.dtype("i4", metadata={"x": []})), cyclic):
        with pytest.raises(TypeError):
            immutable.seal_result(replace(_result(), context={"bad": value}))


def test_structured_numpy_scalar_has_immutable_backing_not_a_writable_copy():
    original = np.array([(1, 2.0)], dtype=[("x", "i4"), ("y", "f8")])[0]
    sealed = immutable.seal_result(replace(_result(), context={"structured": original}))
    scalar = sealed.context["structured"]
    original["x"] = 9
    assert scalar["x"] == 1
    with pytest.raises(ValueError):
        scalar["x"] = 7
    with pytest.raises(ValueError):
        np.asarray(scalar).setflags(write=True)


def test_scientific_identity_is_computed_once_without_content_guard_and_cancel_safe(monkeypatch):
    sealed = immutable.seal_result(_result())
    monkeypatch.setattr(verification, "_content_guard",
                        lambda *a, **kw: pytest.fail("sealed data must not be rescanned"))
    calls = []
    with verification.session_verification_scope() as cache:
        digest = verification.verified_digest("test", sealed, lambda: calls.append(1) or "digest")
        assert verification.verified_digest("test", sealed, lambda: pytest.fail("recomputed")) == digest
    assert verification.verified_digest("test", sealed, lambda: pytest.fail("recomputed")) == digest
    assert calls == [1] and cache.guard_seconds == 0
    stop = Event()
    stop.set()
    with verification.session_verification_scope(cancel=stop):
        with pytest.raises(CancelledError):
            verification.verified_digest("test", sealed, lambda: "no")


def test_shared_digest_singleflight_and_receipts_do_not_keep_result_alive():
    sealed = immutable.seal_result(_result())
    calls = []
    with ThreadPoolExecutor(max_workers=4) as worker:
        values = list(worker.map(lambda _, result=sealed: verification.verified_digest(
            "test", result, lambda: calls.append(1) or "digest"), range(16)))
    assert values == ["digest"] * 16 and calls == [1]
    reference, identity = weakref.ref(sealed), id(sealed)
    del sealed
    gc.collect()
    assert reference() is None and identity not in immutable._records


def test_preview_branch_and_complete_cohort_reuse_sealed_source(monkeypatch):
    original = _result()
    packed = pack_estimator_branches("causal_vqf", {"causal_vqf": original,
        "gyro_only": replace(original, algorithm_name="gyro")})
    sealed = immutable.seal_result(packed)
    digest = _result_sha256(sealed)
    branches = iter_estimator_branches(sealed)
    assert all(immutable.is_sealed_result(row) for row in branches.values())
    for key, value in iter_estimator_branches(sealed).items():
        assert value is branches[key]
    branches.clear()
    assert len(iter_estimator_branches(sealed)) == 2
    assert project_result(sealed, make_analysis_specification(sealed)) is sealed
    reduced = project_result(sealed, make_analysis_specification(
        sealed, cohort_trial_ids=(next(iter(sealed.trial_series)),)))
    assert immutable.is_sealed_result(reduced)
    cache = PreviewCache()
    stamp = source_stamp(sealed)
    monkeypatch.setattr(verification, "_content_guard",
                        lambda *a, **kw: pytest.fail("sealed preview must not rescan"))
    for _ in range(2):
        with cache.source(sealed, digest, Event()) as preview:
            assert preview is sealed and source_stamp(preview) == stamp


def test_history_reuses_oversized_live_result_but_rejects_file_corruption(tmp_path, monkeypatch):
    from test_session_history import _save

    path, _ = _save(tmp_path)
    catalogue = history.load_session_history(path, max_cache_bytes=0)["runs"]
    result = catalogue.resolve("RUN-0")
    monkeypatch.setattr(history, "_scientific_identities",
                        lambda *a: pytest.fail("resident result already verified"))
    assert catalogue.resolve("RUN-0") is result
    artifact = path.parent / catalogue.descriptor("RUN-0").artifact
    content = bytearray(artifact.read_bytes())
    content[len(content)//2] ^= 1
    artifact.write_bytes(content)
    with pytest.raises(history.HistoryIntegrityError, match="checksum"):
        catalogue.resolve("RUN-0")


def test_saved_live_identity_preserves_json_sequence_semantics(monkeypatch):
    from cervical_imu_lab.persistence.hashing import canonicalize
    from cervical_imu_lab.services import scientific_identity
    from cervical_imu_lab.services.calibration_review import configuration_sha256

    original = _result()
    original.diagnostics["sensor_ids"] = ["S1", "S2"]
    original.context.update({
        "trial_processing_evidence": {"trial": {"ids": ["S1", "S2"]}},
        "trial_video_alignments": {"trial": {"limitations": ["manual"]}},
        "processing_geometry_by_trial": {"trial": {"coordinates": [[1., 2.], [3., 4.]]}},
    })
    sealed = immutable.seal_result(original)
    assert configuration_sha256(sealed.parameters) == configuration_sha256(original.parameters)
    digest = _result_sha256(sealed)
    assert digest == _result_sha256(original)
    assert canonicalize(sealed.diagnostics["sensor_ids"]) == canonicalize(original.diagnostics["sensor_ids"])
    assert pack_estimator_branches("causal_vqf", {
        "causal_vqf": original, "gyro_only": sealed,
    }).diagnostics["estimator_branches"]["shared_processing_sha256"]
    original.diagnostics["sensor_ids"].reverse()
    assert canonicalize(sealed.diagnostics["sensor_ids"]) != canonicalize(original.diagnostics["sensor_ids"])
    assert _result_sha256(original) != digest
    original.context["trial_video_alignments"]["trial"]["limitations"].append("changed")
    with pytest.raises(ValueError, match="exact frozen trial/video alignments"):
        pack_estimator_branches("causal_vqf", {"causal_vqf": original, "gyro_only": sealed})
    monkeypatch.setattr(scientific_identity, "_uncached_result_sha256",
                        lambda *_: pytest.fail("Sealed scientific identity must remain cached"))
    assert _result_sha256(sealed) == digest


def test_saved_alignment_works_with_live_registry_methods_and_shared_comparison():
    from test_shared_video_measurement_invariants import dataset_fixture, retained_run

    from cervical_imu_lab.estimation.comparison_specs import EvidenceDigest
    from cervical_imu_lab.services.shared_video_registry import SharedVideoRegistry
    from cervical_imu_lab.ui.methods_video_reference import MethodsVideoReference
    from cervical_imu_lab.video.shared_comparison import compare_trial
    from cervical_imu_lab.video.trial_alignment import synchronization

    original = retained_run()
    sealed = immutable.seal_result(original)
    alignment = sealed.context["trial_video_alignments"]["E1_1"]
    assert synchronization(alignment) == synchronization(
        original.context["trial_video_alignments"]["E1_1"])
    registry = SharedVideoRegistry()
    dataset = dataset_fixture()
    registry.bind(sealed.run_id, "E1_1", dataset, alignment)
    revision = registry.revision
    registry.bind(sealed.run_id, "E1_1", dataset,
                  original.context["trial_video_alignments"]["E1_1"])
    assert registry.revision == revision
    tab = SimpleNamespace(
        _shared_video_registry=registry, current_parent_source=lambda: sealed,
        current_parent_run=lambda: EvidenceDigest(sealed.run_id, "a" * 64),
        _selected_trial_ids=lambda: ("E1_1",),
    )
    assert MethodsVideoReference._video_reference_inputs(tab)[2][0][0] == "E1_1"
    comparison = compare_trial(sealed, "E1_1", dataset,
                               original.context["trial_video_alignments"]["E1_1"])
    assert comparison["binding"]["trial_id"] == "E1_1"
    assert comparison["available"], comparison.get("reason")


def test_methods_processing_snapshot_is_identical_for_saved_and_live_source():
    from test_shared_video_measurement_invariants import retained_run

    from cervical_imu_lab.estimation.comparison_specs import EvidenceDigest
    from cervical_imu_lab.ui.methods_run_binding import MethodsRunBinding

    original = retained_run()
    original.context["trial_processing_evidence"] = {"E1_1": {
        "sensor_ids": ["S1"], "axes_sensor_frame": [[1., 0., 0.]],
        "explained_variance": [1.], "source_sha256": "a" * 64,
        "calibration_window_s": [0., 1.], "calibration_thresholds": {
            "minimum_acc_norm_g": .9, "maximum_acc_norm_g": 1.1,
            "maximum_corrected_gyro_rms_deg_s": 1.,
        },
    }}
    tab = SimpleNamespace(
        current_parent_source=lambda: original,
        current_parent_run=lambda: EvidenceDigest(original.run_id, "a" * 64),
        _selected_trial_ids=lambda: ("E1_1",),
    )
    expected = MethodsRunBinding.parent_processing_snapshot(tab)
    sealed = immutable.seal_result(original)
    tab.current_parent_source = lambda: sealed
    assert MethodsRunBinding.parent_processing_snapshot(tab) == expected
