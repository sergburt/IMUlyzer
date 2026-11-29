"""Bounded update batching for in-process content guards, not scientific IDs.

SHA-256 receives the exact original byte stream. Batching avoids repeated GIL
handoffs between numerical worker hashes and active Python GUI callbacks.
"""

import hashlib


class BufferedGuardSHA256:
    """Consume bytes now; retain at most 1 MiB of pending stream contents."""

    limit = 1024 * 1024

    def __init__(self, *, metrics=None):
        self._digest = hashlib.sha256()
        self._pending = bytearray()
        self._metrics = metrics
        if metrics is not None:
            metrics.update(sha_update_calls=0, sha_update_bytes=0, sha_buffer_peak_bytes=0)

    def _update(self, data):
        self._digest.update(data)
        if self._metrics is not None:
            self._metrics["sha_update_calls"] += 1
            self._metrics["sha_update_bytes"] += len(data)

    def _flush(self):
        if self._pending:
            self._update(self._pending)
            self._pending.clear()

    def update(self, data):
        # Guard payloads are bytes or contiguous, one-dimensional byte views.
        # Large buffers keep the existing direct hashing path without a copy.
        if len(data) >= self.limit:
            self._flush()
            self._update(data)
            return
        if len(self._pending) + len(data) > self.limit:
            self._flush()
        # Do not retain a mutable memoryview to be read at some later flush.
        self._pending.extend(data)
        if self._metrics is not None:
            self._metrics["sha_buffer_peak_bytes"] = max(
                self._metrics["sha_buffer_peak_bytes"], len(self._pending))

    def hexdigest(self):
        self._flush()
        return self._digest.hexdigest()
