"""Timing never grants scientific readiness or turns estimates into completion."""

from cervical_imu_lab.ui.tab_load_progress import TabLoadProgress, TimingHistory, timing_key


def test_elapsed_queue_active_and_estimate_are_distinct():
    clock = [10.0]
    progress = TabLoadProgress(now=lambda: clock[0])
    clock[0] = 75
    label = progress.label("processing", (30, 60))
    assert "Queued" in label and "Elapsed: 1 min 05 s" in label
    assert "estimate unavailable" in label
    progress.begin()
    progress.observe("Decode verified result artifact")
    clock[0] = 85
    label = progress.label("processing", (30, 60))
    assert "about 20 s–50 s" in label and "Waiting: 1 min 05 s" in label
    assert "Decode verified result artifact" in label
    assert progress.snapshot()["active_seconds"] == 10
    clock[0] = 150
    assert "longer than previous loads" in progress.label("processing", (30, 60))
    assert "Cancelling" in progress.label("processing", cancelling=True)


def test_first_load_has_no_fabricated_eta_and_install_is_timed():
    clock = [0.0]
    progress = TabLoadProgress(now=lambda: clock[0])
    progress.begin()
    assert "no matching completed load yet" in progress.label("analysis")
    clock[0] = 8
    progress.installing()
    clock[0] = 11
    assert progress.snapshot()["install_seconds"] == 3
    assert progress.snapshot()["active_seconds"] == 11


def test_history_is_bounded_persistent_and_corrupt_history_is_optional(tmp_path):
    path = tmp_path / "timings.json"
    history = TimingHistory(path)
    assert history.range("a" * 64) is None
    for value in range(10, 17):
        history.record("a" * 64, value)
    restored = TimingHistory(path)
    assert restored.rows["a" * 64] == [12, 13, 14, 15, 16]
    assert restored.range("a" * 64) == (10.5, 21)
    path.write_text("not json", encoding="utf-8")
    assert TimingHistory(path).rows == {}
    assert not list(tmp_path.glob("*.tmp"))


def test_keys_separate_inputs_tabs_and_warm_states():
    from types import SimpleNamespace

    state = ["unloaded"]
    catalogue = SimpleNamespace(
        descriptors={"RUN": SimpleNamespace(artifact_sha256="a" * 64)}, state=lambda _: state[0],
    )
    base = timing_key({"source": "R1"}, "analysis", catalogue, False)
    assert len(base) == 64
    assert timing_key({"source": "R2"}, "analysis", catalogue, False) != base
    assert timing_key({"source": "R1"}, "processing", catalogue, False) != base
    assert timing_key({"source": "R1"}, "analysis", catalogue, True) != base
    state[0] = "verified_resident"
    assert timing_key({"source": "R1"}, "analysis", catalogue, False) != base


def test_history_write_failure_never_fails_loading(tmp_path):
    blocker = tmp_path / "not-a-directory"
    blocker.write_text("fixture", encoding="utf-8")
    history = TimingHistory(blocker / "timings.json")
    history.record("b" * 64, 20)
    assert history.range("b" * 64) is not None
