import json

import pytest

from cervical_imu_lab.loading_summary import read_loading_events, summarize_loading_events


def _span(identity, name, thread, start, end=None, parent=None):
    rows = [{"event": "begin", "stage_id": identity, "stage": name,
             "thread": thread, "elapsed_s": start, "parent_id": parent}]
    if end is not None:
        rows.append({"event": "end", "stage_id": identity, "stage": name,
                     "thread": thread, "elapsed_s": end, "status": "completed"})
    return rows


def test_nested_and_parallel_spans_are_not_double_counted():
    events = _span(1, "load", "MainThread", 0, 10)
    events += _span(2, "install", "MainThread", 6, 9, 1)
    events += _span(3, "decode", "worker", 1, 7)
    events += _span(4, "hash", "worker", 3, 5, 3)
    result = summarize_loading_events(events)
    assert result["observed_elapsed_s"] == 10
    assert result["completed_span_union_s"] == 10
    spans = {row["stage"]: row for row in result["completed_spans"]}
    assert spans["load"]["self_within_thread_s"] == 7  # Includes worker wait.
    assert spans["decode"]["self_within_thread_s"] == 4
    assert result["outside_completed_spans_s"] == 0


def test_incomplete_live_spans_and_gaps_do_not_claim_completion():
    events = _span(1, "load", "MainThread", 0)
    events += _span(2, "decode", "worker", 1, 3)
    events += [{"event": "milestone", "stage": "Benchmark event-loop gap", "elapsed_s": 4,
                "gap_s": 1.5, "interval_start_s": 2, "interval_end_s": 3.5}]
    result = summarize_loading_events(events)
    assert result["incomplete_spans"][0]["observed_so_far_s"] == 4
    assert result["completed_span_union_s"] == 2
    assert result["outside_completed_spans_s"] == 2
    assert result["event_loop_gaps"][0]["overlapping_stages"] == ["decode", "load"]
    assert result["peak_working_set_mb"] is None


def test_repeated_calls_and_os_peak_are_separate_from_samples():
    events = _span(1, "hash", "worker", 1, 2) + _span(2, "hash", "worker", 3, 5)
    events[0].update(working_set_mb=10, peak_working_set_mb=20)
    result = summarize_loading_events(events)
    assert result["stage_totals"][0]["calls"] == 2
    assert result["stage_totals"][0]["inclusive_s"] == 3
    assert result["outside_completed_spans_s"] == 1
    assert result["peak_working_set_mb"] == 20
    assert result["max_sampled_working_set_mb"] == 10


def test_live_reader_ignores_only_unfinished_last_line(tmp_path):
    path = tmp_path / "loading.jsonl"
    path.write_text(json.dumps({"elapsed_s": 0}) + '\n{"event":', encoding="utf-8")
    assert read_loading_events(path) == [{"elapsed_s": 0}]
    path.write_text('{bad}\n{"elapsed_s": 0}\n', encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        read_loading_events(path)


def test_empty_and_invalid_interval():
    assert summarize_loading_events([])["completed_spans"] == []
    with pytest.raises(ValueError, match="before"):
        summarize_loading_events(_span(1, "bad", "worker", 3, 2))


def test_canonical_encoding_statistics_are_separate_and_private_fields_ignored():
    result = summarize_loading_events([
        {"elapsed_s": 1, "stage": "Canonical JSON operation statistics", "completed": True,
         "elapsed_seconds": 2, "digest_seconds": .1, "encoding_and_wait_seconds": 1.9,
         "payload_bytes": 100, "chunks": 2, "private_data": "must not appear"},
        {"elapsed_s": 2, "stage": "Canonical JSON operation statistics", "completed": False,
         "elapsed_seconds": 1, "digest_seconds": .1, "encoding_and_wait_seconds": .9,
         "payload_bytes": 50, "chunks": 1},
    ])
    metric = result["canonical_json"]
    assert metric["calls"] == 2
    assert metric["failed_or_cancelled"] == 1
    assert metric["totals"] == {
        "elapsed_seconds": 3, "digest_seconds": .2, "encoding_and_wait_seconds": 2.8,
        "payload_bytes": 150, "chunks": 3,
    }
    assert "private_data" not in repr(result)


def test_artifact_metrics_preserve_partial_reads_without_exposing_extra_fields():
    events = [
        {"elapsed_s": 1, "stage": "Result artifact read statistics", "completed": True,
         "phase_seconds": {"checksum": .2, "json_decode": .4},
         "counts": {"members": 3, "stored_bytes": 100, "private-source": 123}},
        {"elapsed_s": 2, "stage": "Result artifact read statistics", "completed": False,
         "phase_seconds": {"checksum": .1}, "counts": {"members": 2, "stored_bytes": 50}},
    ]
    result = summarize_loading_events(events)["artifact_reads"]
    assert result == {"completed": 1, "failed_or_cancelled": 1,
                      "phase_seconds": {"checksum": .3, "json_decode": .4},
                      "counts": {"members": 5, "stored_bytes": 150}}


def test_guard_summary_separates_worker_cpu_from_wall_time_and_excludes_payloads():
    rows = [{"elapsed_s": 1, "stage": "Scientific guard operation statistics",
             "completed": True, "elapsed_seconds": 5., "thread_cpu_seconds": .5,
             "medium_payloads": 20, "payload_bytes": 50000, "private_input": ["no"],
             "sha_update_calls": 3, "sha_update_bytes": 50100, "sha_buffer_peak_bytes": 1000},
            {"elapsed_s": 2, "stage": "Scientific guard operation statistics",
             "completed": False, "elapsed_seconds": 2., "thread_cpu_seconds": .25,
             "small_payloads": 2, "payload_bytes": 50,
             "sha_update_calls": 1, "sha_update_bytes": 70, "sha_buffer_peak_bytes": 70}]
    result = summarize_loading_events(rows)["scientific_guards"]
    assert result["calls"] == 2 and result["failed_or_cancelled"] == 1
    assert result["totals"]["elapsed_seconds"] == 7
    assert result["totals"]["thread_cpu_seconds"] == .75
    assert result["totals"]["payload_bytes"] == 50050
    assert result["totals"]["sha_update_calls"] == 4
    assert result["totals"]["sha_update_bytes"] == 50170
    assert result["totals"]["sha_buffer_peak_bytes"] == 1000  # Maximum, not summed buffers.
    assert "private_input" not in str(result)
