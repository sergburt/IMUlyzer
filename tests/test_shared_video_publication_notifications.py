"""Completed comparisons reach Publication without opening an analysis tab."""

from copy import deepcopy
from dataclasses import replace

import pytest
from test_imu_comparison_figures import _configuration, _manifest, _result
from test_methods_shared_video_reference import snapshot
from test_shared_video_measurement_invariants import compare, dataset_fixture, frozen_alignment, retained_run

from cervical_imu_lab.estimation.comparison_specs import (
    AnalysisScope,
    EvidenceDigest,
    OrientationEstimator,
    ScopeKind,
)
from cervical_imu_lab.services.shared_video_registry import SharedVideoRegistry, identity
from cervical_imu_lab.ui.shared_video_views import SharedVideoPlots


def registry_and_run():
    registry = SharedVideoRegistry()
    run = retained_run()
    registry.bind(run.run_id, "E1_1", dataset_fixture(), frozen_alignment())
    return registry, run


def test_new_success_emits_once_cache_hits_and_replay_never_calculate(monkeypatch):
    registry, run = registry_and_run()
    received = []
    registry.subscribe_comparisons(received.append)
    revision = registry.revision
    record = registry.compare(run, "E1_1")
    assert record["available"]
    assert len(received) == 1
    assert received[0]["comparison_identities"] == [record["comparison_sha256"]]
    assert registry.revision == revision  # Publication is not a new active binding.
    from cervical_imu_lab.video import shared_comparison

    monkeypatch.setattr(shared_comparison, "compare_trial", lambda *a, **k: pytest.fail("Recalculated"))
    registry.compare(run, "E1_1")
    assert len(received) == 1
    frozen = deepcopy(received[0])
    received[0]["dataset"]["tracking"]["valid"][0][0] = False
    replayed = []
    registry.replay_comparisons(replayed.append)
    assert replayed == [frozen]
    assert registry.revision == revision


def test_restore_requires_explicit_replay_without_implicit_calculation(monkeypatch):
    registry, run = registry_and_run()
    record = registry.compare(run, "E1_1")
    restored = SharedVideoRegistry()
    received = []
    restored.subscribe_comparisons(received.append)
    restored.restore(registry.to_dict())
    assert not received
    from cervical_imu_lab.video import shared_comparison

    monkeypatch.setattr(shared_comparison, "compare_trial", lambda *a, **k: pytest.fail("Recalculated"))
    restored.replay_comparisons()
    assert received[0]["comparison_identities"] == [record["comparison_sha256"]]


def test_failing_subscriber_cannot_fail_completed_calculation():
    registry, run = registry_and_run()
    received = []

    def broken(_source):
        raise RuntimeError("Display is unavailable")

    registry.subscribe_comparisons(broken)
    registry.subscribe_comparisons(received.append)
    assert registry.compare(run, "E1_1")["available"]
    assert len(received) == 1


def methods_result():
    dataset, alignment = dataset_fixture(), frozen_alignment()
    parent = EvidenceDigest("RUN-test", "d" * 64)
    configurations = [
        _configuration(OrientationEstimator.CAUSAL_VQF_6D),
        _configuration(OrientationEstimator.OFFLINE_VQF_6D),
    ]
    evidence = snapshot(parent, dataset, alignment)
    manifest = _manifest(configurations[0], (configurations[1],))
    manifest = replace(
        manifest,
        parent_run=parent,
        scope=AnalysisScope(ScopeKind.CURRENT_TRIAL, ("E1_1",)),
        evidence_snapshots=(evidence,),
        sources=(*manifest.sources, EvidenceDigest(evidence.name, evidence.sha256)),
    )
    result = _result(manifest)
    records = []
    for attempt in result.records:
        configuration = attempt.attempt.configuration
        measured = compare(
            dataset,
            alignment,
            run_id=parent.name,
            run_sha256=parent.sha256,
            configuration_sha256=configuration.configuration_sha256,
        )
        records.append(
            replace(
                attempt,
                output=replace(
                    attempt.output, metadata={**attempt.output.metadata, "shared_video_comparison": measured}
                ),
            )
        )
    return replace(result, records=tuple(records))


def test_methods_native_groups_configs_and_preserves_bindings_and_labels(qtbot):
    from cervical_imu_lab.estimation.comparison_runner import comparison_result_identity_sha256
    from cervical_imu_lab.services.comparison_registry import comparison_execution_sha256

    registry = SharedVideoRegistry()
    received = []
    registry.subscribe_comparisons(received.append)
    result = methods_result()
    before = registry.to_dict()
    assert registry.register_methods_comparisons(result) == 1
    assert len(received) == 1
    source = received[0]
    assert source["source_kind"] == "methods_native"
    assert source["methods_result_sha256"] == comparison_result_identity_sha256(result)
    assert source["methods_execution_sha256"] == comparison_execution_sha256(result)
    assert len(source["comparisons"]) == 2
    assert len(source["comparison_labels"]) == 2
    assert (
        identity({key: value for key, value in source.items() if key != "specification_sha256"})
        == source["specification_sha256"]
    )
    assert registry.to_dict() == before
    assert registry.register_methods_comparisons(result) == 0
    assert len(received) == 1
    plots = SharedVideoPlots()
    qtbot.addWidget(plots)
    plots.restore_specification(source)
    labels = set(source["comparison_labels"].values())
    assert labels.issubset({series.name for series in plots._series[1]})
    plots.set_playhead(0.2)
    plots.tabs.setCurrentIndex(2)
    assert len(received) == 1
    assert labels.issubset({chain.name for chain in plots._chains})


@pytest.mark.parametrize(
    "field,value",
    [
        ("trial_id", "wrong"),
        ("configuration_sha256", "0" * 64),
        ("dataset_sha256", "0" * 64),
        ("run_sha256", "0" * 64),
    ],
)
def test_methods_native_rejects_wrong_frozen_binding(field, value):
    from cervical_imu_lab.persistence.hashing import hash_object

    result = methods_result()
    record = result.records[0].output.metadata["shared_video_comparison"]
    record["binding"][field] = value
    record["comparison_sha256"] = hash_object({k: v for k, v in record.items() if k != "comparison_sha256"})
    registry = SharedVideoRegistry()
    with pytest.raises(ValueError, match="provenance"):
        registry.register_methods_comparisons(result)
    assert not registry._publication_evidence


def test_incomplete_methods_does_not_publish_partial_new_sources():
    from cervical_imu_lab.estimation.comparison_runner import AttemptStatus

    registry = SharedVideoRegistry()
    result = methods_result()
    result = _result(
        result.manifest,
        statuses={("E1_1", result.manifest.reference.configuration_sha256): AttemptStatus.FAILED},
    )
    assert registry.register_methods_comparisons(result) == 0
    assert not registry._publication_evidence


def test_registry_identity_scoped_reuse_is_exact_and_mutation_sensitive(monkeypatch):
    import hashlib
    import importlib
    import json

    from cervical_imu_lab.services.session_verification import session_verification_scope

    canonical_json = importlib.import_module("cervical_imu_lab.persistence.canonical_json")
    value = {"unicode": "Δ", "numeric": [1.0, -0.0, None]}
    expected = hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                         allow_nan=False).encode()).hexdigest()
    calls = []
    encoder = canonical_json.canonical_json_sha256

    def encode(*args, **kwargs):
        calls.append(1)
        return encoder(*args, **kwargs)

    monkeypatch.setattr(canonical_json, "canonical_json_sha256", encode)
    with session_verification_scope():
        assert identity(value) == expected
        assert identity(deepcopy(value)) == expected
        assert len(calls) == 1
        value["numeric"][0] = 2.0
        assert identity(value) != expected
        assert len(calls) == 2
