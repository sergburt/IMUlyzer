"""Bounded synthetic timing; never reads a session or modifies original evidence."""

import hashlib
import json
from itertools import islice
from time import perf_counter

from cervical_imu_lab.persistence.canonical_json import canonical_json_sha256, cooperative_json_scope


def main():
    # Distinct numeric rows resemble tracking provenance, not a claimed real RUN.
    value = {"tracking": [[i / 30., i % 8, i * .001, -i * .003] for i in range(200_000)]}
    encoder = json.JSONEncoder(sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    digest = hashlib.sha256()
    chunks = encoder.iterencode(value)
    started = perf_counter()
    while batch := tuple(islice(chunks, 2048)):
        digest.update("".join(batch).encode())
    before = perf_counter() - started
    started = perf_counter()
    with cooperative_json_scope():
        current = canonical_json_sha256(value)
    after = perf_counter() - started
    assert current == digest.hexdigest()
    print(json.dumps({"numeric_values": 800_000, "old_incremental_seconds": before,
                      "bounded_native_seconds": after, "speedup": before / after,
                      "identical_sha256": current}))


if __name__ == "__main__":
    main()
