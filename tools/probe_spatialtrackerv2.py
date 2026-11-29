"""Print a Stage-19 SpatialTrackerV2 compatibility report as JSON."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = APP_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from cervical_imu_lab.video.backends.spatialtracker import (  # noqa: E402
    SpatialTrackerV2ProbeConfig,
    probe_spatialtracker_v2_compatibility,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Probe a separate SpatialTrackerV2 Python 3.11 runtime. "
            "This does not load the model into the main application."
        )
    )
    parser.add_argument("--python", default=sys.executable, help="candidate Python executable")
    parser.add_argument("--repository", help="local SpatialTrackerV2 repository root")
    parser.add_argument("--front-checkpoint", help="local Front model/checkpoint path")
    parser.add_argument("--offline-checkpoint", help="local Offline model/checkpoint path")
    parser.add_argument("--timeout", type=float, default=45.0)
    parser.add_argument(
        "--require-ready",
        action="store_true",
        help="return a non-zero exit code unless the official-path probe is ready",
    )
    args = parser.parse_args()
    report = probe_spatialtracker_v2_compatibility(
        SpatialTrackerV2ProbeConfig(
            python_executable=args.python,
            repository_root=args.repository,
            front_checkpoint=args.front_checkpoint,
            offline_checkpoint=args.offline_checkpoint,
            timeout_s=args.timeout,
        )
    )
    print(json.dumps(report.as_dict(), indent=2, sort_keys=True))
    return 2 if args.require_ready and not report.ready else 0


if __name__ == "__main__":
    raise SystemExit(main())
