from __future__ import annotations

from dataclasses import replace

import pytest
from test_analysis_workspace import source as source
from test_analysis_workspace import workspace as workspace

from cervical_imu_lab.persistence.session_history import (
    RunHistoryDescriptor,
    load_session_history,
    save_session_history,
)


def _catalogue(tmp_path, source):
    another = replace(source, run_id="unvisited-run", generation_id=2)
    path = tmp_path / "history.json"
    save_session_history({"runs": {source.run_id: source, another.run_id: another}}, path)
    return load_session_history(path)["runs"]


def test_descriptor_registration_does_not_hash_or_resolve(workspace, source, tmp_path, monkeypatch):
    import cervical_imu_lab.ui.analysis_workspace as module

    catalogue = _catalogue(tmp_path, source)

    def forbidden(_):
        raise AssertionError("Descriptor registration must not calculate a scientific digest")

    monkeypatch.setattr(module, "result_semantic_sha256", forbidden)
    descriptor = catalogue.descriptor(source.run_id)
    workspace.register_result(descriptor)
    assert workspace.result is None
    assert workspace._runs[source.run_id] is descriptor
    assert workspace._digests[source.run_id] == descriptor.publication_sha256
    assert catalogue.state(source.run_id) == "unloaded"


def test_restore_resolves_only_exact_selected_source(workspace, source, tmp_path, monkeypatch):
    import cervical_imu_lab.ui.session_history_ui as boundary

    catalogue = _catalogue(tmp_path, source)
    requested = []

    def resolve(_owner, value):
        requested.append(value.run_id)
        return catalogue.resolve(value.run_id)

    monkeypatch.setattr(boundary, "resolve_entry", resolve)
    descriptor = catalogue.descriptor(source.run_id)
    workspace.restore_state(
        {"selected_run_id": source.run_id, "source_sha256": descriptor.publication_sha256}, catalogue
    )
    assert requested == [source.run_id]
    assert workspace.result.run_id == source.run_id
    assert not isinstance(workspace.result, RunHistoryDescriptor)
    assert all(isinstance(value, RunHistoryDescriptor) for value in workspace._runs.values())
    assert catalogue.state("unvisited-run") == "unloaded"
    assert workspace.current_specification().source_sha256 == descriptor.publication_sha256


def test_failed_history_selection_is_not_retried_or_substituted(workspace, source, tmp_path, monkeypatch):
    import cervical_imu_lab.ui.session_history_ui as boundary

    catalogue = _catalogue(tmp_path, source)
    requested = []

    def unavailable(_owner, value):
        requested.append(value.run_id)
        raise FileNotFoundError("Exact historical artifact is missing")

    monkeypatch.setattr(boundary, "resolve_entry", unavailable)
    for descriptor in catalogue.descriptors.values():
        workspace.register_result(descriptor)
    workspace.select_result(source.run_id)
    assert requested == [source.run_id]
    assert workspace.result is None
    assert workspace.capture_state()["selected_run_id"] == source.run_id
    assert workspace.source_selector.currentData()["id"] == source.run_id
    assert "missing" in workspace.scope_label.text()


def test_wrong_saved_identity_is_not_resolved(workspace, source, tmp_path, monkeypatch):
    import cervical_imu_lab.ui.session_history_ui as boundary

    catalogue = _catalogue(tmp_path, source)

    def forbidden(*_):
        raise AssertionError("A mismatched saved fingerprint must fail before numerical resolution")

    monkeypatch.setattr(boundary, "resolve_entry", forbidden)
    workspace.restore_state({"selected_run_id": source.run_id, "source_sha256": "0" * 64}, catalogue)
    assert workspace.result is None
    assert workspace.capture_state()["source_sha256"] == "0" * 64
    assert all(catalogue.state(key) == "unloaded" for key in catalogue)


@pytest.mark.parametrize("selection, expected", [
    ({"estimator_selector_schema": 1}, ("causal_vqf",)),
    ({"estimator_branch_ids": [], "estimator_selector_schema": 1}, ()),
    ({"estimator_branch_ids": []}, ("causal_vqf",)),
    ({"estimator_branch_ids": ["causal_vqf"], "estimator_selector_schema": 1}, ("causal_vqf",)),
])
def test_deferred_capture_preserves_estimator_selection_until_source_loads(
        workspace, source, tmp_path, monkeypatch, selection, expected):
    import cervical_imu_lab.ui.session_history_ui as boundary

    catalogue = _catalogue(tmp_path, source)
    descriptor = catalogue.descriptor(source.run_id)
    state = {"selected_run_id": source.run_id,
             "source_sha256": descriptor.publication_sha256, **selection}
    workspace.restore_state(state, catalogue, defer_source=True)
    assert workspace.result is None
    assert not workspace.estimator_selector.isEnabled()
    # The loading manager captures this state before handing it to its worker.
    captured = workspace.capture_state()
    for key in ("estimator_branch_ids", "estimator_selector_schema"):
        assert (key in captured) == (key in state)
        if key in state:
            assert captured[key] == state[key]
    assert catalogue.state(source.run_id) == "unloaded"
    monkeypatch.setattr(boundary, "resolve_entry",
                        lambda _owner, value: catalogue.resolve(value.run_id))
    workspace.restore_state(captured, catalogue)
    assert workspace.estimator_selector.checked_data() == expected
    assert workspace.result.run_id == source.run_id
