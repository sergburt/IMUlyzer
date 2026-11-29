"""Validated worker handoff preserves evidence without a second full restore."""

import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from threading import get_ident

import pytest
from test_shared_video_measurement_invariants import dataset_fixture, frozen_alignment, retained_run

from cervical_imu_lab.services.shared_video_registry import SharedVideoRegistry


def test_registry_identity_preserves_historical_unicode_ascii_contract():
    from cervical_imu_lab.services.session_verification import session_verification_scope
    from cervical_imu_lab.services.shared_video_registry import identity

    value = {"sensor": "S8 · σ · sākums 🧪", "value": [None, 0.2, True]}
    expected = sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                ensure_ascii=True, allow_nan=False).encode()).hexdigest()
    assert identity(value) == expected
    with session_verification_scope():
        assert identity(value) == expected


def snapshot():
    registry = SharedVideoRegistry()
    run = retained_run()
    registry.bind(run.run_id, "E1_1", dataset_fixture(missing=True), frozen_alignment())
    registry.compare(run, "E1_1")
    return registry.to_dict()


def test_prepared_adoption_preserves_subscribers_and_all_evidence_without_rechecking(monkeypatch):
    payload = snapshot()
    prepared = SharedVideoRegistry.prepare_restore(payload)
    restored = SharedVideoRegistry()
    datasets, changes, publications = [], [], []
    restored.subscribe_datasets(datasets.append)
    restored.subscribe(lambda: changes.append(True))
    restored.subscribe_comparisons(publications.append)
    listeners = (restored._listeners, restored._dataset_listeners, restored._comparison_listeners)
    owned = prepared.state["datasets"]

    def forbidden(*args, **kwargs):
        pytest.fail("prepared adoption must not deep-copy/revalidate scientific identities")

    with monkeypatch.context() as patch:
        import cervical_imu_lab.services.shared_video_registry as module
        from cervical_imu_lab.video import measurement_dataset, shared_comparison

        patch.setattr(module, "deepcopy", forbidden)
        patch.setattr(module, "identity", forbidden)
        patch.setattr(measurement_dataset, "validate_dataset", forbidden)
        patch.setattr(shared_comparison, "compare_trial", forbidden)
        restored.restore_prepared(prepared)
    assert restored.datasets is owned
    assert prepared.consumed and not prepared.state
    assert listeners == (restored._listeners, restored._dataset_listeners, restored._comparison_listeners)
    assert len(datasets) == len(owned)
    assert not changes and not publications
    assert restored.to_dict() == payload
    with pytest.raises(ValueError, match="consumed"):
        SharedVideoRegistry().restore_prepared(prepared)


def test_prepared_mutation_is_rejected_before_existing_registry_changes():
    prepared = SharedVideoRegistry.prepare_restore(snapshot())
    next(iter(prepared.state["datasets"].values()))["tracking"]["valid"][0][0] = False
    existing = SharedVideoRegistry()
    before = existing.to_dict()
    with pytest.raises(ValueError, match="changed after verification"):
        existing.restore_prepared(prepared)
    assert existing.to_dict() == before
    assert not prepared.consumed


def test_preparation_copies_untrusted_payload_and_rejects_invalid_identity():
    payload = snapshot()
    prepared = SharedVideoRegistry.prepare_restore(payload)
    original = next(iter(payload["datasets"].values()))
    original["tracking"]["valid"][0][0] = False
    restored = SharedVideoRegistry()
    restored.restore_prepared(prepared)
    assert next(iter(restored.datasets.values()))["tracking"]["valid"][0][0]
    with pytest.raises(ValueError, match="identity mismatch"):
        SharedVideoRegistry.prepare_restore(payload)


def test_replay_prepares_detached_sources_in_worker_but_calls_listeners_on_owner_thread():
    registry = SharedVideoRegistry()
    registry.restore(snapshot())
    owner = get_ident()
    preparation_threads, callback_threads, received = [], [], []

    def first(source):
        callback_threads.append(get_ident())
        source["dataset"]["tracking"]["valid"][0][0] = False

    def second(source):
        callback_threads.append(get_ident())
        received.append(source)

    registry.subscribe_comparisons(first)
    registry.subscribe_comparisons(second)

    def prepare(evidence):
        preparation_threads.append(get_ident())
        return registry.prepare_publication_source(evidence)

    with ThreadPoolExecutor(max_workers=1) as pool:
        registry.replay_comparisons(prepare_source=lambda evidence: pool.submit(prepare, evidence).result())
    assert preparation_threads and all(thread != owner for thread in preparation_threads)
    assert callback_threads and all(thread == owner for thread in callback_threads)
    assert received[0]["dataset"]["tracking"]["valid"][0][0]
    assert next(iter(registry.datasets.values()))["tracking"]["valid"][0][0]
