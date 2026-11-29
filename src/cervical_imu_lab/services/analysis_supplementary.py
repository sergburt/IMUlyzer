"""Supplementary artwork from retained Methods evidence, never new estimation."""

import json
from concurrent.futures import CancelledError
from hashlib import sha256
from pathlib import Path
from threading import RLock

from cervical_imu_lab.estimation.comparison_specs import ComparisonFamily

from . import methods_figures, timing_sensitivity
from .comparison_registry import comparison_execution_sha256, normalize_execution_registry
from .generated_figure_artifact import GeneratedFigureArtifact, json_bytes, prepare_artifact

FIGURES = {
    "S1": ("Parameter sensitivity", "IMU-C3"),
    "S2": ("Trial configuration envelope", "IMU-C4"),
    "S3": ("Trial outcomes across parameter configurations", "IMU-C9"),
    "S4": ("Timing sensitivity", None),
}
SCHEMA = "cervical_imu_lab.supplementary.v1"
VERSION = "supplementary-v1"


def latest_parameter_result(results):
    """Registry order is retained execution order, not the current UI selection.

    Do not skip a newer incomplete study in favour of nicer older results.
    Its availability remains the responsibility of the existing Methods renderer.
    """
    return next(
        (
            r
            for r in reversed(tuple(normalize_execution_registry(results).values()))
            if r.manifest.family is ComparisonFamily.FIXED_PARAMETER_GRID
        ),
        None,
    )


def matches_style(artifact, style=""):
    from .analysis_styles import RENDER_VERSION

    if artifact is None:
        return False
    spec = json.loads(dict(artifact.files)["specification.json"])
    return spec.get("figure_style", "") == style and (
        not style or spec.get("style_renderer") == RENDER_VERSION
    )


def matches_source(artifact, result, summary, style=""):
    """Reuse only artwork for the same saved evidence and summary selection."""
    if not matches_style(artifact, style) or result is None:
        return False
    spec = json.loads(dict(artifact.files)["specification.json"])
    if spec.get("version") != VERSION:
        return False
    if artifact.figure_id == "S4":
        timing_sensitivity.validate_result(result)
        source = {key: result[key] for key in ("run_id", "result_sha256", "generated_at", "branch_id")}
    else:
        video_reference = any(s.name == "methods:video_reference" for s in result.manifest.evidence_snapshots)
        source = methods_figures.specify(
            result, FIGURES[artifact.figure_id][1],
            execution_sha256=comparison_execution_sha256(result),
            sensitivity_summary=summary if artifact.figure_id == "S1" and not video_reference else None,
        ).canonical_payload()
    return json_bytes(spec["source"]) == json_bytes(source)


def prepare(figure_id, result, summary, cancel, style=""):
    """Create immutable exports and preview bytes using the shared Analysis style."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    from .analysis_styles import RENDER_VERSION, encode
    from .comparison_figure_renderers import _DRAWERS, _add_footer, _figure_size
    from .figure_presentation import figure_footnotes_enabled

    style = encode(style)

    if cancel.is_set():
        raise CancelledError()
    title, method_id = FIGURES[figure_id]
    if result is None:
        raise ValueError(
            "No saved timing sweep" if figure_id == "S4" else "No retained parameter-sensitivity run"
        )
    if method_id:
        video_reference = any(s.name == "methods:video_reference" for s in result.manifest.evidence_snapshots)
        spec = methods_figures.specify(
            result,
            method_id,
            execution_sha256=comparison_execution_sha256(result),
            sensitivity_summary=summary if figure_id == "S1" and not video_reference else None,
        )
        data = methods_figures.validated_data(result, spec)
        if data.state.value == "unavailable":
            raise ValueError(data.message)
        fig = Figure(figsize=_figure_size(data.figure_id), facecolor="white")
        FigureCanvasAgg(fig)
        _DRAWERS[data.figure_id](fig, data)
        _add_footer(fig, data)
        source = spec.canonical_payload()
        payload = data.to_dict()
        if figure_id == "S1":
            title += " · " + (
                "absolute video disagreement"
                if video_reference
                else "median absolute paired change"
                if summary == "median_absolute"
                else "signed median paired change"
            )
    else:
        timing_sensitivity.validate_result(result)
        fig = timing_sensitivity.figure(result)
        for text in fig.texts:
            if text.get_position()[1] < 0.15:
                text.set_visible(figure_footnotes_enabled())
        source = {
            "run_id": result["run_id"],
            "result_sha256": result["result_sha256"],
            "generated_at": result["generated_at"],
            "branch_id": result["branch_id"],
        }
        payload = result
    # Use fresh headless figures: never restyle a Methods viewer's cached instance.
    if style:
        title = json.loads(style)["figures"].get(figure_id, {}).get("title") or title
    fig.suptitle(title)
    fig._analysis_figure_id = figure_id
    fig._analysis_style = style
    specification = {
        "schema": SCHEMA,
        "version": VERSION,
        "figure_id": figure_id,
        "title": title,
        "source": source,
        "data_sha256": sha256(json_bytes(payload)).hexdigest(),
    }
    selection = {
        "source_policy": "latest retained execution per study family at generation",
        "analysis_cohort_applied": False,
        "methods_source": source,
    }
    if style:
        specification["figure_style"] = style
        specification["style_renderer"] = RENDER_VERSION
        selection["figure_style"] = style
    return prepare_artifact(figure_id, fig, specification, payload, None, selection, cancel)


class SupplementaryArtifacts:
    """Four lazy, checksummed artifact slots. Saving only copies generated bytes."""

    def __init__(self):
        self.records = {}
        self.loaded = {}
        self.root = None
        self._lock = RLock()

    def remember(self, artifact):
        with self._lock:
            self._remember(artifact)

    def _remember(self, artifact):
        self.loaded[artifact.figure_id] = artifact
        self.records[artifact.figure_id] = {
            "files": {
                name: {"size": len(value), "sha256": sha256(value).hexdigest()}
                for name, value in artifact.files
            }
        }

    def get(self, figure_id):
        with self._lock:
            return self._get(figure_id)

    def _get(self, figure_id):
        if figure_id not in self.records:
            return None
        if figure_id not in self.loaded:
            files = []
            for name, info in self.records[figure_id]["files"].items():
                path = self._path(self.root, figure_id, name)
                if path.stat().st_size != info["size"]:
                    raise ValueError("Saved Supplementary file size changed")
                content = path.read_bytes()
                if sha256(content).hexdigest() != info["sha256"]:
                    raise ValueError("Saved Supplementary checksum mismatch")
                files.append((name, content))
            spec = json.loads(dict(files)["specification.json"])
            if (
                spec.get("schema") != SCHEMA
                or spec.get("figure_id") != figure_id
                or spec.get("data_sha256") != sha256(dict(files)["data.json"]).hexdigest()
            ):
                raise ValueError("Saved Supplementary source identity mismatch")
            self.loaded[figure_id] = GeneratedFigureArtifact(
                figure_id,
                tuple(files),
                tuple((name, info["sha256"]) for name, info in self.records[figure_id]["files"].items()),
            )
        return self.loaded[figure_id]

    @staticmethod
    def _path(root, figure_id, name):
        root = Path(root).resolve()
        path = (root / "analysis" / "supplementary" / figure_id / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError("Supplementary path escapes session")
        return path

    def capture(self, root):
        with self._lock:
            records = self.records.copy()
            artifacts = tuple(self.get(figure_id) for figure_id in records)
        for artifact in artifacts:
            for name, content in artifact.files:
                path = self._path(root, artifact.figure_id, name)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
        return {"schema": SCHEMA, "records": records}

    def restore(self, root, descriptor):
        with self._lock:
            self._restore(root, descriptor)

    def _restore(self, root, descriptor):
        self.records, self.loaded, self.root = {}, {}, Path(root)
        if not descriptor:
            return
        if descriptor.get("schema") != SCHEMA or not isinstance(descriptor.get("records"), dict):
            raise ValueError("Invalid Supplementary artifact catalogue")
        allowed = {
            "figure.png",
            "figure.svg",
            "figure.pdf",
            "data.json",
            "specification.json",
            "selection.json",
        }
        for figure_id, record in descriptor["records"].items():
            if (figure_id not in FIGURES or set(record) != {"files"}
                    or set(record["files"]) not in (allowed, allowed | {"figure.tiff"})):
                raise ValueError("Invalid Supplementary artifact inventory")
            for info in record["files"].values():
                if (
                    set(info) != {"size", "sha256"}
                    or type(info["size"]) is not int
                    or not 0 <= info["size"] <= 512 * 1024 * 1024
                    or not isinstance(info["sha256"], str)
                    or len(info["sha256"]) != 64
                    or any(c not in "0123456789abcdef" for c in info["sha256"])
                ):
                    raise ValueError("Invalid Supplementary asset descriptor")
        self.records = descriptor["records"].copy()
