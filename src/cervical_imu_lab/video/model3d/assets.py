"""Hash-bound STEP ingestion and deterministic diagnostic tessellation."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
CancelCheck = Callable[[], bool]

_SCHEMA_VERSION = "holder-cad-asset-v1"
_MESH_SCHEMA_VERSION = "holder-mesh-v1"
_MILLI_METRE_PATTERN = re.compile(
    r"LENGTH_UNIT\s*\(\s*\)\s*NAMED_UNIT\s*\(\s*\*\s*\)\s*"
    r"SI_UNIT\s*\(\s*\.MILLI\.\s*,\s*\.METRE\.\s*\)",
    re.IGNORECASE,
)
_METRE_PATTERN = re.compile(
    r"LENGTH_UNIT\s*\(\s*\)\s*NAMED_UNIT\s*\(\s*\*\s*\)\s*"
    r"SI_UNIT\s*\(\s*\$\s*,\s*\.METRE\.\s*\)",
    re.IGNORECASE,
)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _canonical_sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _readonly(value: Any, *, dtype: Any, ndim: int, label: str) -> NDArray[Any]:
    output = np.asarray(value, dtype=dtype).copy()
    if output.ndim != ndim:
        raise ValueError(f"{label} must have {ndim} dimensions")
    output.setflags(write=False)
    return output


def _point3(value: Sequence[float], *, label: str) -> tuple[float, float, float]:
    point = np.asarray(value, dtype=np.float64)
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError(f"{label} must contain three finite coordinates")
    return float(point[0]), float(point[1]), float(point[2])


def _freeze_mapping(value: Mapping[str, Any] | None) -> Mapping[str, Any]:
    if value is None:
        return MappingProxyType({})
    return MappingProxyType({str(key): item for key, item in value.items()})


@dataclass(frozen=True, slots=True)
class CadModelFrame:
    """Investigator-declared right-handed local frame inside the CAD asset."""

    origin_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    x_axis: tuple[float, float, float] = (1.0, 0.0, 0.0)
    y_axis: tuple[float, float, float] = (0.0, 1.0, 0.0)
    z_axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
    label: str = "cad_native"

    def __post_init__(self) -> None:
        if not self.label.strip():
            raise ValueError("CAD model-frame label is required")
        origin = _point3(self.origin_mm, label="model-frame origin")
        axes = np.asarray(
            (
                _point3(self.x_axis, label="model-frame x axis"),
                _point3(self.y_axis, label="model-frame y axis"),
                _point3(self.z_axis, label="model-frame z axis"),
            ),
            dtype=np.float64,
        )
        norms = np.linalg.norm(axes, axis=1)
        if not np.allclose(norms, 1.0, rtol=0.0, atol=1e-9):
            raise ValueError("CAD model-frame axes must be unit vectors")
        if not np.allclose(axes @ axes.T, np.eye(3), rtol=0.0, atol=1e-9):
            raise ValueError("CAD model-frame axes must be orthonormal")
        if not np.allclose(np.cross(axes[0], axes[1]), axes[2], rtol=0.0, atol=1e-9):
            raise ValueError("CAD model frame must be right-handed")
        object.__setattr__(self, "origin_mm", origin)
        object.__setattr__(self, "x_axis", tuple(float(v) for v in axes[0]))
        object.__setattr__(self, "y_axis", tuple(float(v) for v in axes[1]))
        object.__setattr__(self, "z_axis", tuple(float(v) for v in axes[2]))

    def to_dict(self) -> dict[str, Any]:
        return {
            "origin_mm": list(self.origin_mm),
            "x_axis": list(self.x_axis),
            "y_axis": list(self.y_axis),
            "z_axis": list(self.z_axis),
            "label": self.label,
        }


@dataclass(frozen=True, slots=True)
class CadLandmark:
    """A reviewed semantic point in native CAD millimetres."""

    name: str
    point_mm: tuple[float, float, float]
    role: str
    reviewed: bool = True

    def __post_init__(self) -> None:
        if not self.name.strip() or not self.role.strip():
            raise ValueError("CAD landmark name and role are required")
        object.__setattr__(self, "point_mm", _point3(self.point_mm, label=self.name))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "point_mm": list(self.point_mm),
            "role": self.role,
            "reviewed": self.reviewed,
        }


def resolve_saved_step(path, expected_sha256, repo_root):
    """Locate identical STEP bytes in this installation or at the user's recorded location."""
    source = Path(path).expanduser()
    candidates = []
    if repo_root is not None:
        folder = Path(repo_root) / "measurments" / "3D models"
        if folder.is_dir():
            candidates = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".step", ".stp"})
            candidates.sort(key=lambda p: p.name.casefold() != source.name.casefold())
    if source.is_absolute():
        candidates.append(source)
    for candidate in candidates:
        if candidate.is_file() and _file_sha256(candidate) == expected_sha256:
            return candidate.resolve()
    return None


@dataclass(frozen=True, slots=True)
class HolderCadAsset:
    """Immutable description of one source STEP file and its reviewed metadata.

    The file is re-hashed before tessellation.  A changed file cannot silently
    reuse the ingestion record or a cached mesh.
    """

    source_path: str
    source_name: str
    source_sha256: str
    size_bytes: int
    units: str
    units_evidence: str
    model_frame: CadModelFrame = field(default_factory=CadModelFrame)
    landmarks: tuple[CadLandmark, ...] = ()
    step_metadata: Mapping[str, Any] = field(default_factory=dict)
    schema_version: str = _SCHEMA_VERSION

    def __post_init__(self) -> None:
        source = Path(self.source_path)
        if not source.is_absolute():
            raise ValueError("CAD source path must be absolute")
        if source.suffix.lower() not in {".step", ".stp"}:
            raise ValueError("holder CAD asset must be a STEP .step/.stp file")
        digest = self.source_sha256.strip().lower()
        if len(digest) != 64:
            raise ValueError("CAD source SHA-256 must contain 64 hexadecimal characters")
        try:
            int(digest, 16)
        except ValueError as error:
            raise ValueError("CAD source SHA-256 must be hexadecimal") from error
        if self.size_bytes <= 0:
            raise ValueError("CAD source file must be non-empty")
        if self.units not in {"mm", "m"}:
            raise ValueError("CAD length units must be explicitly mm or m")
        if not self.units_evidence.strip():
            raise ValueError("CAD units evidence is required")
        landmarks = tuple(self.landmarks)
        names = tuple(item.name for item in landmarks)
        if len(names) != len(set(names)):
            raise ValueError("CAD landmark names must be unique")
        object.__setattr__(self, "source_path", str(source.resolve()))
        object.__setattr__(self, "source_name", source.name)
        object.__setattr__(self, "source_sha256", digest)
        object.__setattr__(self, "landmarks", landmarks)
        object.__setattr__(self, "step_metadata", _freeze_mapping(self.step_metadata))

    @property
    def asset_sha256(self) -> str:
        # Absolute locations are provenance, not scientific identity.  Moving
        # an unchanged STEP file between workstations must preserve this hash.
        return _canonical_sha256(self.identity_dict())

    def landmark(self, name: str) -> CadLandmark:
        for item in self.landmarks:
            if item.name == name:
                return item
        raise KeyError(f"CAD landmark {name!r} is not registered")

    def verify_source(self) -> None:
        source = Path(self.source_path)
        if not source.is_file():
            raise FileNotFoundError(f"registered STEP source is unavailable: {source}")
        if source.stat().st_size != self.size_bytes or _file_sha256(source) != self.source_sha256:
            raise RuntimeError("registered STEP source changed after ingestion")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "source_path": self.source_path,
            "source_name": self.source_name,
            "source_sha256": self.source_sha256,
            "size_bytes": self.size_bytes,
            "units": self.units,
            "units_evidence": self.units_evidence,
            "model_frame": self.model_frame.to_dict(),
            "landmarks": [item.to_dict() for item in self.landmarks],
            "step_metadata": dict(self.step_metadata),
        }

    def identity_dict(self) -> dict[str, Any]:
        payload = self.to_dict()
        payload.pop("source_path")
        payload.pop("source_name")
        return payload


def _step_header_metadata(text: str) -> dict[str, Any]:
    description = re.search(r"FILE_DESCRIPTION\s*\(\s*\(\s*'([^']*)'", text, re.I)
    file_name = re.search(
        r"FILE_NAME\s*\(\s*'([^']*)'\s*,\s*'([^']*)'[^;]*?'([^']*)'\s*,\s*'([^']*)'",
        text,
        re.I | re.S,
    )
    schema = re.search(r"FILE_SCHEMA\s*\(\s*\(\s*'([^']*)'", text, re.I)
    return {
        "file_description": None if description is None else description.group(1),
        "declared_file_name": None if file_name is None else file_name.group(1),
        "declared_timestamp": None if file_name is None else file_name.group(2),
        "preprocessor": None if file_name is None else file_name.group(3),
        "originating_system": None if file_name is None else file_name.group(4),
        "file_schema": None if schema is None else schema.group(1),
    }


def ingest_holder_step(
    path: str | Path,
    *,
    model_frame: CadModelFrame | None = None,
    landmarks: Sequence[CadLandmark] = (),
    units: str = "auto",
) -> HolderCadAsset:
    """Read and hash one immutable STEP source without loading it in-process."""

    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(f"holder STEP source does not exist: {source}")
    if source.suffix.lower() not in {".step", ".stp"}:
        raise ValueError("holder CAD source must use the .step or .stp extension")
    raw = source.read_bytes()
    if not raw:
        raise ValueError("holder STEP source is empty")
    text = raw.decode("latin-1", errors="replace")
    if "ISO-10303-21" not in text[:256].upper():
        raise ValueError("file does not contain an ISO-10303-21 STEP header")
    if units == "auto":
        if _MILLI_METRE_PATTERN.search(text):
            resolved_units = "mm"
            units_evidence = "STEP SI_UNIT(.MILLI.,.METRE.)"
        elif _METRE_PATTERN.search(text):
            resolved_units = "m"
            units_evidence = "STEP SI_UNIT($,.METRE.)"
        else:
            raise ValueError("STEP length units are not explicit; investigator declaration required")
    else:
        resolved_units = units.strip().lower()
        if resolved_units not in {"mm", "m"}:
            raise ValueError("declared STEP units must be mm or m")
        units_evidence = "explicit investigator declaration"
    return HolderCadAsset(
        source_path=str(source),
        source_name=source.name,
        source_sha256=hashlib.sha256(raw).hexdigest(),
        size_bytes=len(raw),
        units=resolved_units,
        units_evidence=units_evidence,
        model_frame=CadModelFrame() if model_frame is None else model_frame,
        landmarks=tuple(landmarks),
        step_metadata=_step_header_metadata(text[:16384]),
    )


@dataclass(frozen=True, slots=True)
class AnalyticalHolderSpec:
    """Explicit non-CAD cuboid used only for tests or degraded preview."""

    width_mm: float
    height_mm: float
    depth_mm: float
    center_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        dimensions = np.asarray((self.width_mm, self.height_mm, self.depth_mm))
        if not np.isfinite(dimensions).all() or np.any(dimensions <= 0.0):
            raise ValueError("analytical holder dimensions must be positive finite millimetres")
        object.__setattr__(self, "center_mm", _point3(self.center_mm, label="analytical centre"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "width_mm": self.width_mm,
            "height_mm": self.height_mm,
            "depth_mm": self.depth_mm,
            "center_mm": list(self.center_mm),
        }


@dataclass(frozen=True, slots=True)
class TessellationRequest:
    linear_deflection_mm: float = 0.25
    canonical_quantum_mm: float = 1e-9
    schema_version: str = _MESH_SCHEMA_VERSION

    def __post_init__(self) -> None:
        values = np.asarray((self.linear_deflection_mm, self.canonical_quantum_mm))
        if not np.isfinite(values).all() or np.any(values <= 0.0):
            raise ValueError("tessellation tolerances must be positive finite millimetres")

    def to_dict(self) -> dict[str, Any]:
        return {
            "linear_deflection_mm": self.linear_deflection_mm,
            "canonical_quantum_mm": self.canonical_quantum_mm,
            "schema_version": self.schema_version,
        }


@dataclass(frozen=True, slots=True, eq=False)
class HolderMesh:
    """Canonical triangular mesh used for rendering and projection only."""

    vertices_mm: FloatArray
    faces: IntArray
    asset_sha256: str
    mesh_sha256: str
    cache_key: str
    mesh_source: str
    engine_identity: str
    request: TessellationRequest
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        vertices = _readonly(self.vertices_mm, dtype=np.float64, ndim=2, label="mesh vertices")
        faces = _readonly(self.faces, dtype=np.int64, ndim=2, label="mesh faces")
        if vertices.shape[1:] != (3,) or not len(vertices) or not np.isfinite(vertices).all():
            raise ValueError("mesh vertices must have finite shape (n, 3)")
        if faces.shape[1:] != (3,) or not len(faces):
            raise ValueError("mesh faces must have triangular shape (m, 3)")
        if np.any(faces < 0) or np.any(faces >= len(vertices)):
            raise ValueError("mesh faces reference invalid vertices")
        for label, value in (
            ("asset SHA-256", self.asset_sha256),
            ("mesh SHA-256", self.mesh_sha256),
            ("cache key", self.cache_key),
        ):
            if len(value) != 64:
                raise ValueError(f"{label} must contain 64 hexadecimal characters")
            int(value, 16)
        if self.mesh_source not in {"freecad_step", "analytical_fallback_not_step_geometry"}:
            raise ValueError("mesh source must preserve STEP versus analytical provenance")
        object.__setattr__(self, "vertices_mm", vertices)
        object.__setattr__(self, "faces", faces)
        object.__setattr__(self, "metadata", _freeze_mapping(self.metadata))

    @property
    def bounds_mm(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        return tuple(self.vertices_mm.min(axis=0)), tuple(self.vertices_mm.max(axis=0))

    def to_manifest_dict(self) -> dict[str, Any]:
        payload = {
            "asset_sha256": self.asset_sha256,
            "mesh_sha256": self.mesh_sha256,
            "cache_key": self.cache_key,
            "mesh_source": self.mesh_source,
            "engine_identity": self.engine_identity,
            "request": self.request.to_dict(),
            "vertex_count": len(self.vertices_mm),
            "face_count": len(self.faces),
            "bounds_mm": [list(item) for item in self.bounds_mm],
            "metadata": dict(self.metadata),
        }
        payload["evidence_sha256"] = _canonical_sha256(payload)
        return payload


class TessellationCancelled(RuntimeError):
    """Raised when a caller cancels isolated CAD tessellation."""


def _canonicalize_mesh(
    vertices: Any,
    faces: Any,
    *,
    quantum_mm: float,
) -> tuple[FloatArray, IntArray]:
    raw_vertices = np.asarray(vertices, dtype=np.float64)
    raw_faces = np.asarray(faces, dtype=np.int64)
    if raw_vertices.ndim != 2 or raw_vertices.shape[1] != 3 or not np.isfinite(raw_vertices).all():
        raise ValueError("tessellator returned invalid vertices")
    if raw_faces.ndim != 2 or raw_faces.shape[1] != 3:
        raise ValueError("tessellator returned invalid triangular faces")
    if np.any(raw_faces < 0) or np.any(raw_faces >= len(raw_vertices)):
        raise ValueError("tessellator returned out-of-range face indices")
    quantized = np.rint(raw_vertices / quantum_mm) * quantum_mm
    unique_vertices, inverse = np.unique(quantized, axis=0, return_inverse=True)
    canonical_faces = inverse[raw_faces]
    nondegenerate = np.apply_along_axis(lambda row: len(set(row.tolist())) == 3, 1, canonical_faces)
    canonical_faces = canonical_faces[nondegenerate]
    if not len(canonical_faces):
        raise ValueError("tessellation did not produce a non-degenerate face")
    # Preserve winding while rotating each triangle to start at its smallest index.
    rotated: list[tuple[int, int, int]] = []
    for face in canonical_faces:
        offset = int(np.argmin(face))
        values = np.roll(face, -offset)
        rotated.append((int(values[0]), int(values[1]), int(values[2])))
    unique_faces = np.asarray(sorted(set(rotated)), dtype=np.int64)
    unique_vertices = np.ascontiguousarray(unique_vertices, dtype=np.float64)
    unique_faces = np.ascontiguousarray(unique_faces, dtype=np.int64)
    unique_vertices.setflags(write=False)
    unique_faces.setflags(write=False)
    return unique_vertices, unique_faces


def _mesh_digest(vertices: FloatArray, faces: IntArray) -> str:
    digest = hashlib.sha256()
    digest.update(_MESH_SCHEMA_VERSION.encode("ascii"))
    digest.update(np.asarray(vertices.shape, dtype="<i8").tobytes())
    digest.update(np.asarray(vertices, dtype="<f8").tobytes(order="C"))
    digest.update(np.asarray(faces.shape, dtype="<i8").tobytes())
    digest.update(np.asarray(faces, dtype="<i8").tobytes(order="C"))
    return digest.hexdigest()


def holder_mesh_content_sha256(vertices: FloatArray, faces: IntArray) -> str:
    """Public canonical geometry hash used by cache and bundle verification."""

    return _mesh_digest(vertices, faces)


def build_analytical_holder_mesh(
    spec: AnalyticalHolderSpec,
    *,
    asset_sha256: str = "0" * 64,
    request: TessellationRequest | None = None,
) -> HolderMesh:
    """Create a clearly labelled cuboid; never claim it came from STEP."""

    request = TessellationRequest() if request is None else request
    cx, cy, cz = spec.center_mm
    hx, hy, hz = spec.width_mm / 2.0, spec.height_mm / 2.0, spec.depth_mm / 2.0
    vertices = np.asarray(
        [
            (cx - hx, cy - hy, cz - hz),
            (cx + hx, cy - hy, cz - hz),
            (cx + hx, cy + hy, cz - hz),
            (cx - hx, cy + hy, cz - hz),
            (cx - hx, cy - hy, cz + hz),
            (cx + hx, cy - hy, cz + hz),
            (cx + hx, cy + hy, cz + hz),
            (cx - hx, cy + hy, cz + hz),
        ]
    )
    faces = np.asarray(
        [
            (0, 2, 1),
            (0, 3, 2),
            (4, 5, 6),
            (4, 6, 7),
            (0, 1, 5),
            (0, 5, 4),
            (1, 2, 6),
            (1, 6, 5),
            (2, 3, 7),
            (2, 7, 6),
            (3, 0, 4),
            (3, 4, 7),
        ]
    )
    vertices, faces = _canonicalize_mesh(
        vertices,
        faces,
        quantum_mm=request.canonical_quantum_mm,
    )
    cache_key = _canonical_sha256(
        {
            "asset_sha256": asset_sha256,
            "request": request.to_dict(),
            "analytical_spec": spec.to_dict(),
            "source": "analytical_fallback_not_step_geometry",
        }
    )
    return HolderMesh(
        vertices_mm=vertices,
        faces=faces,
        asset_sha256=asset_sha256,
        mesh_sha256=_mesh_digest(vertices, faces),
        cache_key=cache_key,
        mesh_source="analytical_fallback_not_step_geometry",
        engine_identity="internal_analytical_cuboid_v1",
        request=request,
        metadata={"analytical_spec": spec.to_dict(), "scientific_role": "test_or_preview_only"},
    )


def _discover_freecad(explicit: str | Path | None) -> Path | None:
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit).expanduser())
    configured = os.environ.get("CERVICAL_IMU_FREECADCMD", "").strip()
    if configured:
        candidates.append(Path(configured).expanduser())
    discovered = shutil.which("FreeCADCmd") or shutil.which("freecadcmd")
    if discovered:
        candidates.append(Path(discovered))
    candidates.extend(
        (
            Path(r"C:\Program Files\FreeCAD 1.1\bin\FreeCADCmd.exe"),
            Path(r"C:\Program Files\FreeCAD 1.0\bin\FreeCADCmd.exe"),
        )
    )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def _engine_identity(executable: Path) -> str:
    stat = executable.stat()
    return _canonical_json(
        {
            "path": str(executable),
            "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
            "sha256": _file_sha256(executable),
        }
    )


def _freecad_tessellate(
    executable: Path,
    asset: HolderCadAsset,
    request: TessellationRequest,
    *,
    cancelled: CancelCheck | None,
) -> tuple[FloatArray, IntArray, dict[str, Any]]:
    script = """\
import json
import sys
import Part

source_path, output_path, deflection_text = sys.argv[-3:]
shape = Part.Shape()
shape.read(source_path)
if shape.isNull():
    raise RuntimeError("FreeCAD loaded a null STEP shape")
vertices, faces = shape.tessellate(float(deflection_text))
payload = {
    "vertices": [[float(p.x), float(p.y), float(p.z)] for p in vertices],
    "faces": [[int(v) for v in face] for face in faces],
    "solid_count": len(shape.Solids),
    "volume_native": float(shape.Volume),
    "bounds_native": [
        float(shape.BoundBox.XMin), float(shape.BoundBox.XMax),
        float(shape.BoundBox.YMin), float(shape.BoundBox.YMax),
        float(shape.BoundBox.ZMin), float(shape.BoundBox.ZMax),
    ],
}
with open(output_path, "w", encoding="utf-8", newline="\\n") as handle:
    json.dump(payload, handle, sort_keys=True, separators=(",", ":"))
"""
    with tempfile.TemporaryDirectory(prefix="cervical_imu_cad_") as temp_name:
        temp = Path(temp_name)
        script_path = temp / "tessellate.py"
        output_path = temp / "mesh.json"
        script_path.write_text(script, encoding="utf-8", newline="\n")
        command = [
            str(executable),
            str(script_path),
            asset.source_path,
            str(output_path),
            format(request.linear_deflection_mm, ".17g"),
        ]
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        while process.poll() is None:
            if cancelled is not None and cancelled():
                process.terminate()
                try:
                    process.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    process.kill()
                raise TessellationCancelled("STEP tessellation was cancelled")
            time.sleep(0.05)
        stdout, stderr = process.communicate()
        if process.returncode != 0 or not output_path.is_file():
            details = (stderr or stdout).strip()[-2000:]
            raise RuntimeError(f"isolated FreeCAD STEP tessellation failed: {details}")
        payload = json.loads(output_path.read_text(encoding="utf-8"))
    unit_scale = 1.0 if asset.units == "mm" else 1000.0
    vertices = np.asarray(payload["vertices"], dtype=np.float64) * unit_scale
    vertices, faces = _canonicalize_mesh(
        vertices,
        payload["faces"],
        quantum_mm=request.canonical_quantum_mm,
    )
    metadata = {
        "solid_count": int(payload["solid_count"]),
        "volume_native": float(payload["volume_native"]),
        "bounds_native": list(payload["bounds_native"]),
        "source_units": asset.units,
        "unit_scale_to_mm": unit_scale,
        "isolated_process": True,
    }
    return vertices, faces, metadata


def _write_mesh_cache(path: Path, mesh: HolderMesh) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            vertices_mm=mesh.vertices_mm,
            faces=mesh.faces,
            manifest_json=np.asarray(_canonical_json(mesh.to_manifest_dict())),
        )
    os.replace(temporary, path)


def _read_mesh_cache(path: Path, request: TessellationRequest) -> HolderMesh:
    with np.load(path, allow_pickle=False) as payload:
        vertices = np.asarray(payload["vertices_mm"], dtype=np.float64)
        faces = np.asarray(payload["faces"], dtype=np.int64)
        manifest = json.loads(str(payload["manifest_json"].item()))
    mesh = HolderMesh(
        vertices_mm=vertices,
        faces=faces,
        asset_sha256=str(manifest["asset_sha256"]),
        mesh_sha256=str(manifest["mesh_sha256"]),
        cache_key=str(manifest["cache_key"]),
        mesh_source=str(manifest["mesh_source"]),
        engine_identity=str(manifest["engine_identity"]),
        request=request,
        metadata=manifest.get("metadata", {}),
    )
    if _mesh_digest(mesh.vertices_mm, mesh.faces) != mesh.mesh_sha256:
        raise RuntimeError("cached holder mesh content hash does not match its manifest")
    return mesh


def tessellate_holder_asset(
    asset: HolderCadAsset,
    cache_directory: str | Path,
    *,
    request: TessellationRequest | None = None,
    freecad_cmd: str | Path | None = None,
    analytical_fallback: AnalyticalHolderSpec | None = None,
    force_analytical_fallback: bool = False,
    cancelled: CancelCheck | None = None,
) -> HolderMesh:
    """Tessellate STEP out-of-process and cache a hash-bound canonical mesh.

    An analytical fallback is used only when explicitly supplied and is always
    labelled ``analytical_fallback_not_step_geometry``.
    """

    request = TessellationRequest() if request is None else request
    if cancelled is not None and cancelled():
        raise TessellationCancelled("STEP tessellation was cancelled before launch")
    asset.verify_source()
    engine = None if force_analytical_fallback else _discover_freecad(freecad_cmd)
    if engine is None:
        if analytical_fallback is None:
            raise FileNotFoundError("FreeCADCmd is unavailable and no explicit analytical fallback exists")
        fallback = build_analytical_holder_mesh(
            analytical_fallback,
            asset_sha256=asset.asset_sha256,
            request=request,
        )
        cache_path = Path(cache_directory) / f"{fallback.cache_key}.npz"
        if cache_path.is_file():
            return _read_mesh_cache(cache_path, request)
        _write_mesh_cache(cache_path, fallback)
        return fallback

    engine_identity = _engine_identity(engine)
    cache_key = _canonical_sha256(
        {
            "asset_sha256": asset.asset_sha256,
            "source_sha256": asset.source_sha256,
            "request": request.to_dict(),
            "engine_identity": engine_identity,
            "source": "freecad_step",
        }
    )
    cache_path = Path(cache_directory) / f"{cache_key}.npz"
    if cache_path.is_file():
        cached = _read_mesh_cache(cache_path, request)
        if cached.asset_sha256 != asset.asset_sha256 or cached.cache_key != cache_key:
            raise RuntimeError("cached holder mesh belongs to different CAD evidence")
        return cached
    vertices, faces, metadata = _freecad_tessellate(
        engine,
        asset,
        request,
        cancelled=cancelled,
    )
    mesh = HolderMesh(
        vertices_mm=vertices,
        faces=faces,
        asset_sha256=asset.asset_sha256,
        mesh_sha256=_mesh_digest(vertices, faces),
        cache_key=cache_key,
        mesh_source="freecad_step",
        engine_identity=engine_identity,
        request=request,
        metadata=metadata,
    )
    _write_mesh_cache(cache_path, mesh)
    return mesh
