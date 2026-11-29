"""Namespace-safe entry point for the standalone Windows package."""

from __future__ import annotations

from cervical_imu_lab.__main__ import main

if __name__ == "__main__":  # pragma: no cover - exercised by packaged smoke tests
    raise SystemExit(main())
