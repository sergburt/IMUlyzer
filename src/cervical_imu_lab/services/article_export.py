"""Frontiers_v8 numbering for separate, frozen generated figure files.

Figures 1–3 are external illustrations and intentionally excluded. Each source
figure remains an independent native 180 mm TIFF, never combined or rescaled.
"""

import json
from concurrent.futures import CancelledError
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO

from .analysis_grid_blocks import GRID_BLOCKS
from .generated_figure_artifact import json_bytes

# (article number, manuscript caption title, component Analysis IDs in A/B/C order)
ARTICLE_FIGURES = (
    (4, "External holder configurations", ("comparison_chain_postures",)),
    (5, "Configurations with fewer retained nodes", ("geometry_retained_postures",)),
    (
        6,
        "Spatial detail omitted by reduced representations",
        ("geometry_phase_summary", "geometry_trial_scores", "geometry_location_scores"),
    ),
    (
        7,
        "Endpoint displacement by node",
        ("sensor_displacement_combined", "comparison_displacement_disagreement"),
    ),
    (
        8,
        "Displacement throughout movement",
        ("comparison_displacement_phase", "comparison_displacement_phase_disagreement"),
    ),
    (
        9,
        "Angular trajectories and paired differences",
        ("comparison_angle_phase", "comparison_angle_disagreement"),
    ),
    (
        10,
        "Endpoint angular changes and paired differences",
        ("endpoint_angle_combined", "comparison_endpoint_disagreement"),
    ),
    (11, "Variability across repeated movements", ("sensor_phase_heatmap",)),
    (12, "Sensitivity to processing parameters", ("S1", "S2", "S3")),
    (13, "Conditional timing diagnostic", ("S4",)),
    (14, "Configurations across the full two-to-eight-node range", ("geometry_retained_postures_full_range",)),
    (15, "Spatial detail omitted across two to eight retained nodes",
     ("geometry_phase_summary_full_range", "geometry_trial_scores_full_range", "geometry_location_scores_full_range")),
)

# Supplementary publication numbers are labels, not Methods' internal S1–S4 IDs.
# Stable component IDs preserve the main-article Figure 12/13 mapping.
SUPPLEMENTARY_FIGURES = (
    *((fid, block.supplementary_code) for fid, block in GRID_BLOCKS.items()
      if block.parent == "comparison_angle_grid"),
    *((fid, block.supplementary_code) for fid, block in GRID_BLOCKS.items()
      if block.parent == "comparison_chain_grid"),
)


def _supplementary_copies(by_id, styles, cancel, progress):
    files, entries = [], []
    for fid, code in SUPPLEMENTARY_FIGURES:
        _check_cancel(cancel)
        block = GRID_BLOCKS[fid]
        name = f"Article/Supplementary/{block.tiff_name}"
        progress.put((len(entries), len(SUPPLEMENTARY_FIGURES), f"Article · Supplementary · {code}"))
        entry = {"code": code, "components": [fid], "file": name,
                 "title": block.title, "source_code": block.code, "trial_ids": list(block.trial_ids)}
        if fid not in by_id:
            entries.append({**entry, "status": "skipped", "reason": "Missing generated figure"})
            continue
        try:
            image, content, digest = _raster(by_id[fid], styles.get(fid, ""))
        except ValueError as exc:
            entries.append({**entry, "status": "skipped", "reason": f"{fid}: {exc}"})
            continue
        size = image.size
        image.close()
        files.append((name, content))
        entries.append({**entry, "status": "exported", "sha256": digest,
                        "size_px": list(size), "dpi": 300, "mode": "RGB",
                        "size_mm": [round(v / 300 * 25.4, 2) for v in size]})
    return files, entries


@dataclass(frozen=True)
class ArticleExport:
    files: tuple[tuple[str, bytes], ...]
    entries: tuple[dict, ...]
    numbering_source: str = "Frontiers_v8.docx"

    @property
    def exported_count(self):
        return sum(row["status"] == "exported" for row in self.entries)


def _check_cancel(cancel):
    if cancel.is_set():
        raise CancelledError()


def _raster(artifact, style):
    """Reject stale/titled artwork; export must not silently fix or rescale it."""
    from PIL import Image

    profile = json.loads(style) if style else {}
    from .analysis_styles import figure_config
    config = figure_config(profile, artifact.figure_id)
    if (
        config.get("show_title") is not False
        or config.get("font_units") != "pt"
        or config.get("article_width_mm") != 180
    ):
        raise ValueError("Regenerate with the current title-free 180 mm Style 3")
    content = dict(artifact.files).get("figure.tiff")
    if content is None:
        raise ValueError("RGB TIFF not generated; regenerate with Style 3")
    digest = sha256(content).hexdigest()
    if dict(artifact.checksums).get("figure.tiff") != digest:
        raise ValueError("Frozen TIFF checksum mismatch")
    with Image.open(BytesIO(content)) as source:
        if (
            source.format != "TIFF"
            or source.mode != "RGB"
            or abs(source.width - 180 / 25.4 * 300) > 1
            or any(abs(float(d) - 300) > 0.01 for d in source.info.get("dpi", (0, 0)))
        ):
            raise ValueError("Expected native 180 mm, 300 dpi RGB TIFF; no resampling allowed")
        source.load()
        return source.copy(), content, digest


def prepare_article_export(artifacts, styles, cancel, progress):
    """Copy independent figures byte-for-byte; preserve suffixes even if missing."""
    by_id = {a.figure_id: a for a in artifacts}
    files, entries = [], []
    expected = sum(len(ids) for _, _, ids in ARTICLE_FIGURES)
    for number, title, ids in ARTICLE_FIGURES:
        for index, fid in enumerate(ids):
            _check_cancel(cancel)
            label = chr(ord("A") + index) if len(ids) > 1 else ""
            suffix = f"_{label}" if label else ""
            name = f"Article/Figure_{number}{suffix}.tiff"
            progress.put((len(entries), expected, f"Article · Figure {number}{suffix}"))
            entry = {"number": number, "panel": label, "title": title,
                     "components": [fid], "file": name}
            if fid not in by_id:
                entries.append({**entry, "status": "skipped",
                                "reason": "Missing generated figure", "missing": [fid]})
                continue
            try:
                image, content, digest = _raster(by_id[fid], styles.get(fid, ""))
            except ValueError as exc:
                entries.append({**entry, "status": "skipped", "reason": f"{fid}: {exc}"})
                continue
            size = image.size
            image.close()
            files.append((name, content))
            entries.append({
                **entry,
                "status": "exported",
                "sha256": digest,
                "sources": [{"figure_id": fid, "tiff_sha256": digest}],
                "size_px": list(size),
                "size_mm": [round(v / 300 * 25.4, 2) for v in size],
                "dpi": 300,
                "mode": "RGB",
            })
    supplementary_files, supplementary_entries = _supplementary_copies(by_id, styles, cancel, progress)
    files.extend(supplementary_files)
    manifest = {
        "schema": "cervical_imu_lab.article_export.v2",
        "numbering_source": "Frontiers_v8.docx for 4–13; additional 2–8-node comparisons 14–15",
        "excluded": [1, 2, 3],
        "layout": "separate source figures; byte-for-byte TIFF copies, no combining or resampling",
        "note": "Insert each file separately at 180 mm width; suffixes retain manuscript order.",
        "figures": entries,
        "supplementary": supplementary_entries,
    }
    files.append(("Article/manifest.json", json_bytes(manifest)))
    files.append(
        (
            "Article/README.txt",
            (
                "Frontiers_v8.docx: generated Figures 4–15. Figures 14/15 add the full 2–8-node range. Figures 1–3 are external illustrations.\n"
                "Each source figure is a separate file; _A/_B/_C retain manuscript order. "
                "Missing/stale parts are listed in manifest.json.\n"
                "Select Style 3, enable all required figures, and regenerate artwork before Export all.\n"
                "No scientific rerun is needed. Export never recalculates data "
                "or removes titles from old rasters.\n"
                "RGB TIFF, 300 dpi, 180 mm width. Original files are copied byte-for-byte.\n"
                "No combined plates or added panel strips. Insert every file at 180 mm.\n"
                "Supplementary/ contains only S1–S12 numbered blocks as TIFFs; combined A3/A5 are excluded.\n"
                "S1–S6: individual external angle trajectories; "
                "S7–S12: individual external chain configurations.\n"
                "Filenames are Figure_S1.tiff through Figure_S12.tiff; manifest titles include Bout X Mx-y. "
                "These S numbers do not change Methods' internal S1–S4 IDs.\n"
                "Supplementary export status and hashes are recorded in this folder's manifest.json.\n"
            ).encode(),
        )
    )
    _check_cancel(cancel)
    progress.put((expected, expected, "Article · complete"))
    return ArticleExport(tuple(files), tuple(entries))
