"""Immutable, already-verified figure files. Export never revisits live sources."""

import csv
import json
import shutil
import tempfile
from concurrent.futures import CancelledError
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
from uuid import uuid4


@dataclass(frozen=True, slots=True)
class GeneratedFigureArtifact:
    figure_id: str
    files: tuple[tuple[str, bytes], ...]
    checksums: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class GeneratedExportReceipt:
    directory: Path
    files: tuple[Path, ...]
    file_hashes: tuple[tuple[str, str], ...]
    receipt_id: str
    created_at: str
    session_id: str | None = None
    journal_saved: bool = False
    journal_error: str = ""
    article_exported: int | None = None
    article_expected: int = 0

    def ledger_entry(self):
        return {"at": self.created_at, "receipt_id": self.receipt_id, "run_id": "",
                "specification_sha256": None, "mode": "frozen_generated",
                "kind": type(self).__name__, "file_hashes": dict(self.file_hashes),
                "files": [str(path) for path in self.files]}


def json_bytes(value):
    from .scientific_identity import _json_value

    return json.dumps(_json_value(value), ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def prepare_artifact(figure_id, figure, specification, data, table, state, cancel, *, timing=None):
    """Generation-time work only: preserve vector art, high-resolution raster and data."""
    files = []
    if figure is not None and any(getattr(figure, "_direction_reviews", {}).values()):
        # Render provenance belongs beside the selection, not in frozen numeric
        # data/specification hashes. Retain the original angular test separately.
        state = {**state, "direction_presentation": {
            "reviews": figure._direction_reviews,
            "numerical_sign_diagnostics": figure._direction_sign_diagnostics,
        }}
    span = timing or (lambda *_: nullcontext())
    if figure is not None:
        from .figure_typography import apply_figure_typography

        apply_figure_typography(figure)
        for extension in ("png", "svg", "pdf"):
            if cancel.is_set():
                raise CancelledError()
            stream = BytesIO()
            with span(f"Render export {extension.upper()}"):
                figure.savefig(stream, format=extension, dpi=300,
                               metadata={"Creator": "Cervical IMU Lab"})
            files.append((f"figure.{extension}", stream.getvalue()))
        profile = json.loads(getattr(figure, "_analysis_style", "") or "{}")
        config = profile.get("figures", {}).get(getattr(figure, "_analysis_figure_id", ""), {})
        if config.get("font_units") == "pt":
            if cancel.is_set():
                raise CancelledError()
            # Reuse the exact 300 dpi raster: no extra scientific render and no
            # resampling. TIFF must be RGB rather than Matplotlib's RGBA output.
            from PIL import Image

            with span("Encode RGB TIFF"), Image.open(BytesIO(dict(files)["figure.png"])) as png:
                rgba = png.convert("RGBA")
                rgb = Image.new("RGB", rgba.size, "white")
                rgb.paste(rgba, mask=rgba.getchannel("A"))
                stream = BytesIO()
                rgb.save(stream, format="TIFF", dpi=(300, 300), compression="tiff_lzw")
                files.append(("figure.tiff", stream.getvalue()))
    with span("Serialize CSV and JSON"):
        if table is not None:
            stream = StringIO(newline="")
            writer = csv.writer(stream)
            writer.writerow(table["headers"])
            writer.writerows(table["rows"])
            files.append(("table.csv", stream.getvalue().encode("utf-8")))
        files.extend((
            ("specification.json", json_bytes(specification)),
            ("data.json", json_bytes(data if data is not None else table)),
            ("selection.json", json_bytes(state)),
        ))
    if cancel.is_set():
        raise CancelledError()
    with span("Hash generated assets"):
        checksums = tuple((name, sha256(value).hexdigest()) for name, value in files)
    return GeneratedFigureArtifact(figure_id, tuple(files), checksums)


def export_generated(artifacts, directory, cancel, progress, *, skipped=(), journal=None,
                     folder_names=None, export_label=None, groups=(), article=None):
    """Copy private immutable bytes atomically. No source hashing, plotting or calculation."""
    artifacts = tuple(artifacts)
    if not artifacts:
        raise ValueError("Generate at least one available figure before exporting")
    folders = tuple(folder_names) if folder_names is not None else tuple(
        f"figure-{index:03d}" for index in range(1, len(artifacts) + 1))
    if len(folders) != len(artifacts) or len(set(f.casefold() for f in folders)) != len(folders):
        raise ValueError("Export folder names must uniquely match the figures")
    for name in (*folders, *groups):
        path = Path(name)
        if (path.is_absolute() or path.drive or not path.parts or
                any(part in {".", ".."} or any(c in part for c in ':*?"<>|') for part in path.parts)):
            raise ValueError("Invalid relative export folder")
    article_files = article.files if article is not None else ()
    # Additional artwork shares the same atomic transaction and receipt. Keep
    # its namespace separate from the existing numbered/source directories.
    article_names = [name for name, _ in article_files]
    if len(set(n.casefold() for n in article_names)) != len(article_names):
        raise ValueError("Duplicate Article export file")
    for name in article_names:
        path = Path(name)
        main_file = len(path.parts) == 2 and path.parts[0] == "Article"
        supplementary_tiff = (len(path.parts) == 3 and path.parts[:2] == ("Article", "Supplementary")
                              and path.suffix.lower() == ".tiff")
        if (not (main_file or supplementary_tiff) or path.is_absolute() or path.drive
                or any(part in {".", ".."} for part in path.parts)
                or any(c in name for c in ':*?"<>|')):
            raise ValueError("Invalid Article export file")
    if article is not None and any(Path(name).parts[0].casefold() == "article" for name in folders):
        raise ValueError("Article export folder is reserved")
    if export_label is not None and (
        not export_label or any(c in export_label for c in '/\\:*?"<>|')
        or export_label in {".", ".."}
    ):
        raise ValueError("Invalid export name")
    root = Path(directory).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".publication-export-", dir=root))
    destination = root / (
        export_label + " — " + datetime.now().strftime("%Y-%m-%d %H-%M-%S-%f") if export_label else
        "publication-" + datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid4().hex[:10])
    entries = []
    try:
        for group in groups:
            (temporary / group).mkdir(parents=True, exist_ok=True)
        for index, artifact in enumerate(artifacts, 1):
            if cancel.is_set():
                raise CancelledError()
            # Catalogue labels never become user-controlled paths.
            folder_name = folders[index - 1]
            folder = temporary / folder_name
            folder.mkdir(parents=True)
            for name, content in artifact.files:
                if cancel.is_set():
                    raise CancelledError()
                (folder / name).write_bytes(content)
            entries.append({"figure_id": artifact.figure_id, "directory": folder_name,
                            "sha256": dict(artifact.checksums)})
            progress.put((index, len(artifacts), artifact.figure_id))
        article_hashes = []
        for name, content in article_files:
            if cancel.is_set():
                raise CancelledError()
            target = temporary / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(content)
            article_hashes.append((name, sha256(content).hexdigest()))
        manifest_payload = {
            "schema": "cervical_imu_lab.generated_figure_export.v1",
            "source": "frozen generated figure files; Article records its sources in Article/manifest.json",
            "figures": entries, "skipped": list(skipped),
        }
        if article is not None:
            manifest_payload["article"] = {
                "directory": "Article", "numbering_source": article.numbering_source,
                "exported": article.exported_count, "expected": len(article.entries),
                "figures": article.entries, "sha256": dict(article_hashes),
            }
        manifest = json_bytes(manifest_payload)
        (temporary / "manifest.json").write_bytes(manifest)
        if cancel.is_set():
            raise CancelledError()
        temporary.rename(destination)
        hashes = tuple((str(destination / folders[index - 1] / name), digest)
                       for index, artifact in enumerate(artifacts, 1) for name, digest in artifact.checksums)
        hashes += ((str(destination / "manifest.json"), sha256(manifest).hexdigest()),)
        hashes += tuple((str(destination / name), digest) for name, digest in article_hashes)
        receipt = GeneratedExportReceipt(destination, tuple(Path(path) for path, _ in hashes), hashes,
                                         uuid4().hex, datetime.now(UTC).isoformat(),
                                         session_id=journal[1] if journal else None,
                                         article_exported=article.exported_count if article is not None else None,
                                         article_expected=len(article.entries) if article is not None else 0)
        if journal:
            from dataclasses import replace

            from cervical_imu_lab.persistence.session_store import SessionStore

            try:
                SessionStore(journal[0]).save_export_receipt(journal[1], receipt.ledger_entry())
                receipt = replace(receipt, journal_saved=True)
            except Exception as exc:
                receipt = replace(receipt, journal_error=str(exc))
        return receipt
    except BaseException:
        # Only our newly-created incomplete directory can be removed.
        if temporary.parent == root and temporary.name.startswith(".publication-export-"):
            shutil.rmtree(temporary, ignore_errors=True)
        raise
