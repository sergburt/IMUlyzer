"""Render the author-supplied editable workflow diagram from its embedded Draw.io SVG."""

import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from .layout import DPI
from .pages import raster_formats


def _browser():
    for command in ("google-chrome", "chromium", "chromium-browser", "msedge", "chrome"):
        if exe := shutil.which(command):
            return exe
    for root in ("ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"):
        if directory := os.environ.get(root):
            for binary in ("Google/Chrome/Application/chrome.exe", "Microsoft/Edge/Application/msedge.exe"):
                path = Path(directory) / binary
                if path.is_file():
                    return str(path)
    raise FileNotFoundError("Figure 2 requires Chrome, Edge or Chromium to render its Draw.io text.")


def workflow_page():
    source = Path(__file__).resolve().parents[2] / "resources/article/workflow.drawio.svg"
    svg = source.read_bytes()
    width_mm, height_mm = 180, 161.32856
    size = tuple(round(mm * DPI / 25.4) for mm in (width_mm, height_mm))
    browser = _browser()
    with TemporaryDirectory(prefix="imulyzer-workflow-", ignore_cleanup_errors=True) as tmp:
        directory = Path(tmp)
        drawing = directory / "workflow.svg"
        drawing.write_bytes(svg)
        html = directory / "figure.html"
        html.write_text(
            f'<meta charset="utf-8"><style>@page{{size:{width_mm}mm {height_mm}mm;margin:0}}'
            "*{margin:0;padding:0}html{color-scheme:light;background:white}"
            f"img{{display:block;width:{size[0]}px;height:{size[1]}px}}"
            f"@media print{{img{{width:{width_mm}mm;height:{height_mm}mm}}}}</style>"
            f'<img src="{drawing.as_uri()}">',
            encoding="utf8",
        )
        args = [
            browser,
            "--headless",
            "--disable-gpu",
            "--disable-extensions",
            "--no-first-run",
            "--hide-scrollbars",
            "--disable-background-networking",
            "--force-device-scale-factor=1",
            "--allow-file-access-from-files",
            f"--user-data-dir={directory / 'profile'}",
        ]
        screenshot, pdf = directory / "drawing.png", directory / "drawing.pdf"
        try:
            for options in (
                [f"--window-size={size[0]},{size[1] + 180}", f"--screenshot={screenshot}"],
                ["--no-pdf-header-footer", f"--print-to-pdf={pdf}"],
            ):
                subprocess.run(
                    [*args, *options, html.as_uri()],
                    check=True,
                    capture_output=True,
                    timeout=60,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            with Image.open(screenshot) as image:
                page = image.crop((0, 0, *size)).convert("RGB")
            outputs = raster_formats(page)
            outputs["pdf"] = pdf.read_bytes()
        except (subprocess.SubprocessError, OSError) as exc:
            raise ValueError(f"Could not render the Figure 2 workflow diagram: {exc}") from exc
    return outputs, size, svg
