"""Retirement must remove feature engines, not merely hide their widgets."""

from __future__ import annotations

import ast
import importlib.util
import os
import subprocess
import sys
from pathlib import Path


PACKAGE = Path(__file__).resolve().parents[1] / "src" / "cervical_imu_lab"
RETIRED_PREFIXES = (
    "cervical_imu_lab.services.stage_k_",
    "cervical_imu_lab.services.stage14_",
    "cervical_imu_lab.services.publications2",
    "cervical_imu_lab.services.publication_sources",
    "cervical_imu_lab.services.shared_video_publication_source",
    "cervical_imu_lab.services.validation_report",
    "cervical_imu_lab.services.validation_interferences",
    "cervical_imu_lab.services.auxiliary_publication_source",
    "cervical_imu_lab.video.stage_k_",
    "cervical_imu_lab.video.capstone_",
    "cervical_imu_lab.ui.stage_k_",
    "cervical_imu_lab.ui.stage14_",
    "cervical_imu_lab.ui.publication_",
    "cervical_imu_lab.ui.publications2_",
    "cervical_imu_lab.ui.validation_report_",
    "cervical_imu_lab.ui.validation_publication",
)


def test_retired_engines_absent_and_no_remaining_static_imports():
    failures = []
    for path in PACKAGE.rglob("*.py"):
        relative = path.relative_to(PACKAGE).with_suffix("")
        parts = relative.parts
        module = "cervical_imu_lab." + ".".join(parts)
        package = module if parts[-1] == "__init__" else module.rpartition(".")[0]
        package = package.removesuffix(".__init__")
        if module.startswith(RETIRED_PREFIXES):
            failures.append(f"Retired engine still shipped: {relative}")
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            names = []
            if isinstance(node, ast.Import):
                names = [item.name for item in node.names]
            elif isinstance(node, ast.ImportFrom):
                name = "." * node.level + (node.module or "")
                resolved = importlib.util.resolve_name(name, package)
                names = [resolved, *(resolved + "." + item.name for item in node.names)]
            elif (
                isinstance(node, ast.Call) and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
                and (
                    isinstance(node.func, ast.Name) and node.func.id == "__import__"
                    or isinstance(node.func, ast.Attribute) and node.func.attr == "import_module"
                )
            ):
                names = [node.args[0].value]
            for name in names:
                if name.startswith(RETIRED_PREFIXES):
                    failures.append(f"{relative}:{node.lineno}: {name}")
    assert not failures, "\n".join(failures)


def test_fresh_seven_tab_workbench_has_no_retired_runtime_imports(tmp_path):
    """Isolated child cannot inherit stale modules, settings, or a real session."""
    script = r'''
import sys
from pathlib import Path
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication
from cervical_imu_lab.services import DemoWorkbenchAdapter
from cervical_imu_lab.ui import workbench
root = Path(sys.argv[1])
workbench.QSettings = lambda *a, **k: QSettings(str(root / "appearance.ini"), QSettings.IniFormat)
app = QApplication([])
w = workbench.WorkbenchWindow(DemoWorkbenchAdapter(), root,
    session_root=root / "sessions", restore_session=False)
try:
    assert w.is_initialized
    assert [w.tabs.tabText(i) for i in range(w.tabs.count())] == [
        "Sessions", "Data", "Processing", "Video", "3D", "Methods", "Analysis"]
    for name in ("stage_k_workspace", "publication_workspace", "publications2_workspace"):
        assert not hasattr(w, name), name
    assert w.sessions.new("Retirement smoke", "imu")
    session_id = w.sessions.record["session_id"]
    assert w.sessions.save()
    assert w.sessions.open(session_id)
    app.processEvents()
    prefixes = tuple(sys.argv[2:])
    loaded = [name for name in sys.modules if name.startswith(prefixes)]
    assert not loaded, loaded
finally:
    w.sessions.can_close = lambda: True
    w.close()
    app.processEvents()
print("seven tabs, save/reopen, no retired imports")
'''
    env = dict(os.environ)
    env.update(
        QT_QPA_PLATFORM="offscreen",
        CERVICAL_IMU_SESSION_ROOT=str(tmp_path / "sessions"),
        CERVICAL_IMU_PROCESSING_LOG_ROOT=str(tmp_path / "logs"),
        CERVICAL_IMU_TAPNEXT_CACHE_ROOT=str(tmp_path / "tapnext"),
        PYTHONPATH=str(PACKAGE.parent),
    )
    completed = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path), *RETIRED_PREFIXES],
        env=env, cwd=tmp_path, capture_output=True, text=True, timeout=90,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
