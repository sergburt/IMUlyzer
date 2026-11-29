"""Pure source/index preparation; no Qt objects cross this worker boundary."""

from pathlib import Path

import numpy as np

from cervical_imu_lab.persistence.hashing import hash_file

from .session_load_io import load_checkpoint


def prepare_video_source(source: Path, reader_factory):
    """Return an indexed reader with all native decoder handles closed.

    Readers reopen their playback cursor on the receiving thread. The prepared
    object owns only metadata, arrays and its lock, not a QObject or active codec.
    A cancelled/failed preparation closes its decoder too. Fresh byte verification
    remains authoritative even if a decoder has a legacy metadata hash cache.
    """
    digest = hash_file(source)
    load_checkpoint()
    reader = reader_factory(source)
    try:
        load_checkpoint()
        timestamps = np.array(reader.timestamps(), dtype=float, copy=True)
        if timestamps.ndim != 1 or not timestamps.size:
            raise ValueError("video has no usable presentation-timestamped frames")
        if not np.all(np.isfinite(timestamps)) or np.any(np.diff(timestamps) <= 0.0):
            raise ValueError("video presentation timestamps are not strictly increasing")
        declared = getattr(reader.metadata, "source_sha256", "")
        if declared and declared != digest:
            raise ValueError("video reader identity does not match verified source bytes")
        if hash_file(source) != digest:
            raise ValueError("video source changed during timestamp preparation")
        load_checkpoint()
        timestamps.setflags(write=False)
        return reader, timestamps, digest
    finally:
        reader.close()
