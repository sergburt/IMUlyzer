"""Run the installed TAPNext++ diagnostic also exposed by the compiled app."""

from __future__ import annotations

import argparse
from pathlib import Path

from cervical_imu_lab.video.tapnext_diagnostic import run


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    return run(parser.parse_args().output)


if __name__ == "__main__":
    raise SystemExit(main())
