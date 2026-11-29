"""Read-only timing summaries; never interpret summed spans as total load time."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path


def read_loading_events(path):
    """Permit one unfinished final JSON line while inspecting a live log."""
    lines = Path(path).read_text(encoding="utf-8").splitlines(keepends=True)
    events = []
    for index, line in enumerate(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if index == len(lines) - 1 and not line.endswith("\n"):
                break
            raise
        events.append(row)
    return events


def _union_duration(intervals):
    total, right = 0.0, None
    for start, end in sorted(intervals):
        total += max(0.0, end - max(start, right if right is not None else start))
        right = max(end, right if right is not None else end)
    return total


def summarize_loading_events(events):
    """Report intervals, gaps and peaks, without exposing sampled stack paths.

    Per-thread self time subtracts direct child intervals only. It includes waits
    for workers and is NOT CPU time; it must not be summed across threads.
    Missing end events remain explicitly incomplete, never 'completed' estimates.
    """
    if not events:
        return {"observed_elapsed_s": 0.0, "completed_spans": [], "incomplete_spans": []}
    starts, ends = {}, {}
    for row in events:
        if row.get("event") == "begin":
            starts[row["stage_id"]] = row
        elif row.get("event") == "end":
            ends[row["stage_id"]] = row
    spans = []
    for identity, begin in starts.items():
        end = ends.get(identity)
        if end is None:
            continue
        start_s, end_s = float(begin["elapsed_s"]), float(end["elapsed_s"])
        if end_s < start_s:
            raise ValueError("Loading span ends before it begins")
        spans.append({
            "stage_id": identity, "parent_id": begin.get("parent_id"),
            "stage": begin["stage"], "thread": begin.get("thread", "unknown"),
            "start_s": start_s, "end_s": end_s,
            "duration_s": round(end_s - start_s, 6), "status": end.get("status", "unknown"),
        })
    children = defaultdict(list)
    for span in spans:
        children[(span["thread"], span["parent_id"])].append((span["start_s"], span["end_s"]))
    aggregate = {}
    for span in spans:
        direct = children[(span["thread"], span["stage_id"])]
        clipped = [(max(a, span["start_s"]), min(b, span["end_s"])) for a, b in direct]
        span["self_within_thread_s"] = round(
            max(0.0, span["duration_s"] - _union_duration(clipped)), 6
        )
        key = (span["thread"], span["stage"])
        group = aggregate.setdefault(key, {
            "thread": key[0], "stage": key[1], "calls": 0,
            "inclusive_s": 0.0, "self_within_thread_s": 0.0, "max_s": 0.0,
        })
        group["calls"] += 1
        group["inclusive_s"] += span["duration_s"]
        group["self_within_thread_s"] += span["self_within_thread_s"]
        group["max_s"] = max(group["max_s"], span["duration_s"])
    last = max(float(row.get("elapsed_s", 0)) for row in events)
    first = min(float(row.get("elapsed_s", 0)) for row in events)
    covered = _union_duration([(span["start_s"], span["end_s"]) for span in spans])
    observed_spans = spans + [
        {"stage": row["stage"], "start_s": row["elapsed_s"], "end_s": last}
        for identity, row in starts.items() if identity not in ends
    ]
    gaps = []
    for row in events:
        if row.get("stage") != "Benchmark event-loop gap":
            continue
        a, b = row.get("interval_start_s"), row.get("interval_end_s")
        gaps.append({
            "gap_s": row["gap_s"], "start_s": a, "end_s": b,
            "overlapping_stages": sorted({
                span["stage"] for span in observed_spans
                if a is not None and b is not None and span["start_s"] < b and span["end_s"] > a
            }),
        })
    peaks = [row["peak_working_set_mb"] for row in events if row.get("peak_working_set_mb") is not None]
    samples = [row["working_set_mb"] for row in events if row.get("working_set_mb") is not None]
    artifact_phases, artifact_counts = defaultdict(float), defaultdict(int)
    artifact_completed = artifact_incomplete = 0
    allowed_phases = {"read_decompress", "json_decode", "checksum", "sequence_validation",
                      "array_decode", "canonicalization", "sequence_copy", "graph_reconstruction"}
    allowed_counts = allowed_phases | {"members", "compressed_bytes", "stored_bytes",
                                       "decoded_nodes", "estimated_expanded_bytes"}
    for row in events:
        if row.get("stage") != "Result artifact read statistics":
            continue
        if row.get("completed"):
            artifact_completed += 1
        else:
            artifact_incomplete += 1
        for phase, duration in row.get("phase_seconds", {}).items():
            if phase in allowed_phases:
                artifact_phases[phase] += float(duration)
        for key, count in row.get("counts", {}).items():
            if key in allowed_counts:
                artifact_counts[key] += int(count)
    guard_totals = defaultdict(float)
    guard_calls = guard_incomplete = 0
    for row in events:
        if row.get("stage") != "Scientific guard operation statistics":
            continue
        guard_calls += 1
        guard_incomplete += not row.get("completed", False)
        for key in ("elapsed_seconds", "thread_cpu_seconds", "payload_bytes",
                    "small_payloads", "medium_payloads", "large_payloads",
                    "sha_update_calls", "sha_update_bytes"):
            guard_totals[key] += row.get(key, 0)
        guard_totals["sha_buffer_peak_bytes"] = max(
            guard_totals["sha_buffer_peak_bytes"], row.get("sha_buffer_peak_bytes", 0))
    json_totals = defaultdict(float)
    json_calls = json_incomplete = 0
    for row in events:
        if row.get("stage") != "Canonical JSON operation statistics":
            continue
        json_calls += 1
        json_incomplete += not row.get("completed", False)
        for key in ("elapsed_seconds", "digest_seconds", "encoding_and_wait_seconds",
                    "payload_bytes", "chunks"):
            json_totals[key] += row.get(key, 0)
    return {
        "observed_elapsed_s": round(last - first, 6),
        "completed_span_union_s": round(covered, 6),
        "outside_completed_spans_s": round(max(0.0, last - first - covered), 6),
        "peak_working_set_mb": max(peaks) if peaks else None,
        "max_sampled_working_set_mb": max(samples) if samples else None,
        "completed_spans": spans,
        "incomplete_spans": [{
            "stage_id": identity, "stage": row["stage"], "thread": row.get("thread"),
            "observed_so_far_s": round(last - row["elapsed_s"], 6),
        } for identity, row in starts.items() if identity not in ends],
        "unmatched_end_ids": sorted(set(ends) - set(starts)),
        "stage_totals": sorted(aggregate.values(), key=lambda row: -row["inclusive_s"]),
        "event_loop_gaps": sorted(gaps, key=lambda row: -row["gap_s"]),
        "artifact_reads": {
            "completed": artifact_completed, "failed_or_cancelled": artifact_incomplete,
            "phase_seconds": {key: round(value, 6) for key, value in sorted(artifact_phases.items())},
            "counts": dict(sorted(artifact_counts.items())),
        },
        "scientific_guards": {
            "calls": guard_calls, "failed_or_cancelled": guard_incomplete,
            "totals": {key: round(value, 6) for key, value in sorted(guard_totals.items())},
        },
        "canonical_json": {
            "calls": json_calls, "failed_or_cancelled": json_incomplete,
            "totals": {key: round(value, 6) for key, value in sorted(json_totals.items())},
        },
        "limitations": [
            "Nested inclusive durations overlap; do not sum them.",
            "Per-thread self durations include worker waits, not CPU time; do not sum across threads.",
            "Overlapping stages locate a gap but do not prove its cause.",
            "Last observed event and sampled memory are not responsiveness or peak-memory guarantees.",
            "Artifact phases are exclusive within a read, not across workers; "
            "they include partial failed reads.",
            "Guard thread CPU and wall time differ; their difference alone does not prove GIL contention.",
        ],
    }


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize_loading_events(read_loading_events(args.log)), indent=2))


if __name__ == "__main__":
    main()
