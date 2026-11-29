"""Restoration detaches one source off-thread, then reuses it across branches."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from threading import get_ident

from test_shared_video_workbench_integration import shared_window  # noqa: F401

from cervical_imu_lab.ui.shared_video_controller import refresh_shared_measurements


def test_restore_copies_one_source_for_all_branches(shared_window, monkeypatch):  # noqa: F811
    from cervical_imu_lab.ui import session_load_io

    window, run, _ = shared_window
    tab = window.video_tracking_tab
    registry = window.shared_video_registry
    record = deepcopy(tab._shared_comparison_records[0])
    tab._restoring_shared_evidence = True
    tab._imu_branches = {"first": run, "second": run}
    owner = get_ident()
    captures, copies, comparisons = [], [], []
    original = registry.reference_input

    def capture(*args):
        captures.append(get_ident())
        return original(*args)

    def compare(*args, **kwargs):
        comparisons.append(kwargs["allow_calculation"])
        return deepcopy(record)

    def dispatch(label, function, *args, **kwargs):
        def perform():
            copies.append((label, get_ident()))
            return function(*args, **kwargs)

        with ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(perform).result()

    monkeypatch.setattr(registry, "reference_input", capture)
    monkeypatch.setattr(registry, "compare", compare)
    monkeypatch.setattr(session_load_io, "load_data", dispatch)
    refresh_shared_measurements(tab)
    assert captures == [owner]
    assert [label for label, _ in copies] == [
        "Copy saved Video comparison source", "Copy saved shared-video plot data",
    ]
    assert all(thread != owner for _, thread in copies)
    assert comparisons == [False, False]
    dataset_key = tab.shared_plots.dataset["dataset_sha256"]
    assert tab.shared_plots.dataset is not registry.datasets[dataset_key]
