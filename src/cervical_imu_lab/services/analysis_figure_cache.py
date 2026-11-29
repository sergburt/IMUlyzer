"""Portable, source-bound Analysis artwork. No executable object serialization.

The catalogue is metadata-only. Assets are checked once on first use and then
held as immutable bytes. Saved evidence is never rewritten when a renderer
version changes; incompatible artwork is simply not reused as a live preview.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from threading import RLock

from .analysis_selection import AnalysisSpecification
from .analysis_state_compatibility import RETIRED_EXPERIMENTAL_IDS
from .generated_figure_artifact import GeneratedFigureArtifact, json_bytes

SCHEMA = "cervical_imu_lab.analysis_figure_cache.v1"
# Bump when scientific drawing/selection semantics change, not for UI-only edits.
RENDERER_VERSION = "analysis-shared-artwork-20260924-v6-reviewed-direction-compact-chains"
INDEX = "analysis/generated/index.json"
FILES = frozenset({"figure.png", "figure.svg", "figure.pdf", "data.json",
                   "specification.json", "selection.json"})
FILE_INVENTORIES = (FILES, FILES | {"figure.tiff"})


def renderer_identity():
    from matplotlib import rcParams

    from .figure_presentation import figure_footnotes_enabled, figure_metadata_enabled
    from .figure_typography import typography_identity

    return sha256(repr((RENDERER_VERSION, typography_identity(), figure_metadata_enabled(),
                        figure_footnotes_enabled(), sorted(rcParams.items()))).encode("utf-8")).hexdigest()


def _path(root, relative):
    root = Path(root).resolve()
    if not isinstance(relative, str) or "\\" in relative:
        raise ValueError("Invalid Analysis artifact path")
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or path == root or Path(relative).is_absolute():
        raise ValueError("Analysis artifact escapes its snapshot")
    return path


def _digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


@dataclass(frozen=True)
class CachedAnalysisFigure:
    analysis: AnalysisSpecification
    figure_id: str
    connections: bool
    specification_sha256: str
    artifact: GeneratedFigureArtifact


class AnalysisFigureCache:
    """Immutable in-memory assets and lazy, strict descriptors from a session."""

    def __init__(self):
        self._records = {}
        self._loaded = {}
        self._root = None
        self._lock = RLock()

    @staticmethod
    def key(analysis, figure_id, connections):
        return (analysis.sha256, figure_id, bool(connections))

    def remember(self, analysis, specification, artifact, connections):
        if artifact.figure_id in RETIRED_EXPERIMENTAL_IDS:
            raise ValueError("Experimental figures are retired")
        names = dict(artifact.files)
        if set(names) not in FILE_INVENTORIES or set(dict(artifact.checksums)) != set(names):
            raise ValueError("Incomplete generated Analysis artifact")
        if (specification.figure_id != artifact.figure_id
                or specification.result_sha256 != analysis.source_sha256):
            raise ValueError("Analysis artifact source mismatch")
        exported_sha256 = json.loads(names["specification.json"])["specification_sha256"]
        key = self.key(analysis, artifact.figure_id, connections)
        digest = sha256(json_bytes(list(key))).hexdigest()
        metadata = {
            "analysis": analysis.canonical_payload(), "analysis_sha256": analysis.sha256,
            "figure_id": artifact.figure_id, "connections": bool(connections),
            "specification_sha256": exported_sha256, "renderer": renderer_identity(),
            "files": {name: {"path": f"analysis/generated/{digest}/{name}",
                               "size": len(value), "sha256": sha256(value).hexdigest()}
                      for name, value in artifact.files},
        }
        with self._lock:
            self._records[key] = metadata
            self._loaded[key] = CachedAnalysisFigure(analysis, artifact.figure_id,
                                                    bool(connections), exported_sha256, artifact)

    def get(self, analysis, figure_id, connections):
        if figure_id in RETIRED_EXPERIMENTAL_IDS:
            return None  # Carry old files forward, never offer them as live artwork.
        key = self.key(analysis, figure_id, connections)
        with self._lock:
            record = self._records.get(key)
            if record is None or record["renderer"] != renderer_identity():
                return None
            if key in self._loaded:
                return self._loaded[key]
            files = []
            for name, info in record["files"].items():
                path = _path(self._root, info["path"])
                if not path.is_file() or path.stat().st_size != info["size"]:
                    raise ValueError(f"Saved Analysis figure missing or changed: {name}")
                value = path.read_bytes()
                if sha256(value).hexdigest() != info["sha256"]:
                    raise ValueError(f"Saved Analysis figure checksum mismatch: {name}")
                files.append((name, value))
            content = dict(files)
            specification = json.loads(content["specification.json"])
            selection = json.loads(content["selection.json"])
            from .scientific_figures import FIGURE_SPEC_SCHEMA
            from .scientific_identity import _canonical_sha256

            if (specification.get("schema") != FIGURE_SPEC_SCHEMA
                    or specification.get("figure_id") != figure_id
                    or specification.get("run_id") != analysis.source_run_id
                    or specification.get("result_sha256") != analysis.source_sha256
                    or AnalysisSpecification.from_filters(specification.get("filters", {})) != analysis
                    or selection.get("analysis_specification") != analysis.canonical_payload()
                    or selection.get("paired_connections") is not bool(connections)
                    or _canonical_sha256(json.loads(content["data.json"])) !=
                    specification.get("figure_data_sha256")):
                raise ValueError("Saved Analysis figure provenance mismatch")
            claimed = specification.pop("specification_sha256", None)
            if claimed != record["specification_sha256"] or claimed != _canonical_sha256(specification):
                raise ValueError("Saved Analysis figure specification mismatch")
            artifact = GeneratedFigureArtifact(figure_id, tuple(files), tuple(
                (name, info["sha256"]) for name, info in record["files"].items()))
            loaded = CachedAnalysisFigure(analysis, figure_id, bool(connections),
                                          record["specification_sha256"], artifact)
            self._loaded[key] = loaded
            return loaded

    def capture(self, root):
        """Write only already-generated assets; safe to call from save_io worker."""
        with self._lock:
            for key, record in self._records.items():
                loaded = self._loaded.get(key)
                content = dict(loaded.artifact.files) if loaded else None
                for name, info in record["files"].items():
                    value = content[name] if content else _path(self._root, info["path"]).read_bytes()
                    if len(value) != info["size"] or sha256(value).hexdigest() != info["sha256"]:
                        raise ValueError(f"Cannot save changed Analysis artifact: {name}")
                    path = _path(root, info["path"])
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(value)
            index = _path(root, INDEX)
            index.parent.mkdir(parents=True, exist_ok=True)
            index.write_bytes(json_bytes({"schema": SCHEMA, "records": list(self._records.values())}))
            return {"schema": SCHEMA, "index": INDEX, "count": len(self._records)}

    def restore(self, root, descriptor):
        """Validate index only; numerical RUNs and figure bytes remain unopened."""
        if not descriptor:
            return
        if (set(descriptor) != {"schema", "index", "count"} or descriptor["schema"] != SCHEMA
                or descriptor["index"] != INDEX):
            raise ValueError("Unsupported Analysis artifact catalogue")
        index = _path(root, descriptor["index"])
        if index.stat().st_size > 16 * 1024 * 1024:
            raise ValueError("Analysis artifact catalogue exceeds metadata limit")
        payload = json.loads(index.read_text(encoding="utf-8"))
        if set(payload) != {"schema", "records"} or payload["schema"] != SCHEMA:
            raise ValueError("Unsupported Analysis artifact index")
        if not isinstance(payload["records"], list) or len(payload["records"]) != descriptor["count"]:
            raise ValueError("Invalid Analysis artifact inventory")
        records = {}
        for record in payload["records"]:
            if set(record) != {"analysis", "analysis_sha256", "figure_id", "connections",
                               "specification_sha256", "renderer", "files"}:
                raise ValueError("Unsupported Analysis artifact record")
            analysis = AnalysisSpecification.from_dict(record["analysis"])
            from .analysis_catalogue import FIGURE_HOMES

            if (record["analysis_sha256"] != analysis.sha256 or type(record["connections"]) is not bool
                    or not _digest(record["specification_sha256"])
                    or record["figure_id"] not in ({f for ids in FIGURE_HOMES.values() for f in ids}
                                                  | RETIRED_EXPERIMENTAL_IDS)
                    or not isinstance(record["renderer"], str)
                    or set(record["files"]) not in FILE_INVENTORIES):
                raise ValueError("Invalid Analysis artifact identity")
            paths = set()
            for name, info in record["files"].items():
                if (set(info) != {"path", "size", "sha256"} or type(info["size"]) is not int
                        or not 0 <= info["size"] <= 512 * 1024 * 1024 or not _digest(info["sha256"])):
                    raise ValueError("Invalid Analysis artifact file descriptor")
                _path(root, info["path"])
                if info["path"] in paths or Path(info["path"]).name != name:
                    raise ValueError("Duplicate or mismatched Analysis artifact file path")
                paths.add(info["path"])
            key = self.key(analysis, record["figure_id"], record["connections"])
            if key in records:
                raise ValueError("Duplicate Analysis artifact")
            records[key] = record
        with self._lock:
            self._root, self._records, self._loaded = Path(root).resolve(), records, {}
