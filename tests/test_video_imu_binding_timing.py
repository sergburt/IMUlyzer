"""Fine timing must not change exact RUN identity or saved branch visibility."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from cervical_imu_lab.ui.video_workbench import VideoTrackingWorkbench


@pytest.mark.parametrize("selected", [[], ["causal_vqf"]])
def test_loading_spans_preserve_binding_order_and_exact_saved_selection(monkeypatch, selected):
    from cervical_imu_lab import loading_diagnostics
    from cervical_imu_lab.services import analysis_selection, estimator_branches

    events, items, labels = [], [], []
    result = SimpleNamespace(run_id="exact-run")
    branch = object()

    @contextmanager
    def stage(label, **options):
        assert options == {"nested_only": True, "observe": False}
        events.append(("begin", label))
        yield
        events.append(("end", label))

    monkeypatch.setattr(loading_diagnostics, "loading_stage", stage)
    monkeypatch.setattr(analysis_selection, "result_semantic_sha256",
                        lambda value: "root-hash" if value is result else "branch-hash")
    monkeypatch.setattr(estimator_branches, "iter_estimator_branches",
                        lambda value: {"causal_vqf": branch})
    tab = SimpleNamespace(
        _imu_run=None, _imu_identity=None,
        _saved_imu_binding={"run_sha256": "root-hash", "selected_branch_ids": selected},
        imu_estimator_selector=SimpleNamespace(
            clear=items.clear,
            add_check_item=lambda label, key, checked: items.append((key, checked))),
        imu_run_label=SimpleNamespace(setText=labels.append),
        _refresh_comparison=lambda: events.append(("operation", "comparison")),
        _update_action_state=lambda: events.append(("operation", "actions")),
    )
    VideoTrackingWorkbench.set_imu_run(tab, result)
    assert tab._imu_run is result and tab._imu_result is result
    assert tab._imu_identity == "root-hash"
    assert tab._imu_branch_identities == {"causal_vqf": "branch-hash"}
    assert items == [("causal_vqf", bool(selected))]
    spans = [label for kind, label in events if kind == "begin"]
    assert spans == [
        "Video IMU root semantic identity", "Video IMU estimator branch projection",
        "Video IMU branch semantic identities", "Video IMU selector population",
        "Video IMU comparison refresh", "Video IMU action state",
    ]
    assert [label for kind, label in events if kind == "operation"] == ["comparison", "actions"]
    before = list(events)
    VideoTrackingWorkbench.set_imu_run(tab, result)
    assert events == before  # Exact already-bound owner remains a no-op.
