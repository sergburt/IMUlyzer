"""Windows/PySide6 application entry point."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from cervical_imu_lab import __version__
from cervical_imu_lab.loading_diagnostics import loading_event, loading_stage, start_loading_log


def _discover_repo_root() -> Path:
    """Find the immutable measurement repository in source and packaged layouts."""

    seeds = (Path.cwd(), Path(__file__).resolve(), Path(sys.executable).resolve())
    checked: set[Path] = set()
    for seed in seeds:
        for candidate in (seed, *seed.parents):
            candidate = candidate.resolve()
            if candidate in checked:
                continue
            checked.add(candidate)
            if (candidate / "measurments" / "csv" / "initial_coordinates.xlsx").is_file():
                return candidate
    return Path(__file__).resolve().parents[3]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="cervical-imu-lab")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=_discover_repo_root(),
        help="parent IMUlyzer repository containing measurments/",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="use the explicitly labelled deterministic UI fixture instead of measurements",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="construct the real adapter and every workbench tab, process events, then exit",
    )
    parser.add_argument(
        "--screenshot",
        type=Path,
        default=None,
        help="save a rendered workbench screenshot and exit",
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument(
        "--validate-release",
        type=Path,
        metavar="OUTPUT",
        help="run isolated non-neural package/UI/library diagnostics into a new directory, then exit",
    )
    parser.add_argument(
        "--validate-tapnext-corrections",
        type=Path,
        metavar="OUTPUT",
        help="run installed TAPNext++ synthetic execution/export smoke into a new directory, then exit",
    )
    return parser


def _app_root() -> Path:
    if "__compiled__" in globals() or getattr(sys, "frozen", False):
        # Nuitka standalone or PyInstaller's flat one-folder distribution.
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    if arguments.validate_release is not None:
        from cervical_imu_lab.release_diagnostics import run as run_release_diagnostics

        return run_release_diagnostics(arguments.validate_release)
    if arguments.validate_tapnext_corrections is not None:
        from cervical_imu_lab.video.tapnext_diagnostic import run as run_tapnext_diagnostic

        return run_tapnext_diagnostic(arguments.validate_tapnext_corrections)
    repo_root = arguments.repo_root.expanduser().resolve()
    start_loading_log()
    try:
        with loading_stage("Initialize numerical adapter and imports"):
            if arguments.demo:
                from cervical_imu_lab.services import DemoWorkbenchAdapter

                adapter = DemoWorkbenchAdapter()
            else:
                from cervical_imu_lab.core_adapter import CorpusWorkbenchAdapter

                adapter = CorpusWorkbenchAdapter(repo_root, app_root=_app_root())
    except Exception as exc:
        print(f"Cervical IMU Lab initialization failed: {exc}", file=sys.stderr)
        if not arguments.smoke_test and arguments.screenshot is None:
            from cervical_imu_lab.ui.session_recovery_window import run_session_recovery

            return run_session_recovery(repo_root, str(exc))
        return 2

    if arguments.smoke_test or arguments.screenshot is not None:
        from PySide6.QtWidgets import QApplication

        from cervical_imu_lab.ui import WorkbenchWindow

        app = QApplication.instance() or QApplication(["cervical-imu-lab-smoke"])
        window = WorkbenchWindow(adapter=adapter, repo_root=repo_root)
        window.show_for_startup()
        for _ in range(8):
            app.processEvents()
        if not window.is_initialized:
            window.close()
            return 3
        if arguments.screenshot is not None:
            target = arguments.screenshot.expanduser().resolve()
            target.parent.mkdir(parents=True, exist_ok=True)
            if not window.grab().save(str(target)):
                window.close()
                return 4
        window.close()
        app.processEvents()
        return 0

    with loading_stage("Import graphical workbench"):
        from cervical_imu_lab.ui import run_workbench

    loading_event("Launching graphical workbench")
    return run_workbench(adapter=adapter, repo_root=repo_root)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = ["main"]
