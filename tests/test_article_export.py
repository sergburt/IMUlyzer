"""Manuscript suffixes, independent byte-identical TIFFs and atomic export."""

import json
from concurrent.futures import CancelledError
from hashlib import sha256
from io import BytesIO
from queue import Queue
from threading import Event

import pytest
from PIL import Image

from cervical_imu_lab.services.analysis_styles import builtin_styles, encode
from cervical_imu_lab.services.article_export import ARTICLE_FIGURES, ArticleExport, prepare_article_export
from cervical_imu_lab.services.generated_figure_artifact import GeneratedFigureArtifact, export_generated


@pytest.fixture
def artwork():
    style = encode(builtin_styles()["Style 3"])
    artifacts = []
    for i, fid in enumerate(fid for _, _, ids in ARTICLE_FIGURES for fid in ids):
        image = Image.new("RGB", (2125, 50 + i), (20 + i * 10, 100, 170))
        stream = BytesIO()
        image.save(stream, format="TIFF", dpi=(300, 300), compression="tiff_lzw")
        files = (
            ("figure.tiff", stream.getvalue()),
            ("specification.json", b"{}"),
            ("data.json", b'{"unaltered":true}'),
        )
        artifacts.append(
            GeneratedFigureArtifact(fid, files, tuple((n, sha256(b).hexdigest()) for n, b in files))
        )
    return artifacts, {a.figure_id: style for a in artifacts}


def test_manuscript_numbering():
    from cervical_imu_lab.services.analysis_catalogue import FIGURE_NUMBERS

    assert {n: tuple(FIGURE_NUMBERS.get(fid, fid) for fid in ids) for n, _, ids in ARTICLE_FIGURES} == {
        4: ("A4",),
        5: ("A32",),
        6: ("A33", "A35", "A36"),
        7: ("A13", "A14"),
        8: ("A15", "A16"),
        9: ("A1", "A2"),
        10: ("A11", "A12"),
        11: ("A25",),
        12: ("S1", "S2", "S3"),
        13: ("S4",),
        14: ("A38",),
        15: ("A39", "A40", "A41"),
    }


def test_complete_export_preserves_pixels_fonts_hashes_and_sources(artwork, tmp_path):
    artifacts, styles = artwork
    original = tuple(artifacts)
    article = prepare_article_export(artifacts, styles, Event(), Queue())
    assert article.exported_count == 22
    receipt = export_generated(
        artifacts,
        tmp_path,
        Event(),
        Queue(),
        article=article,
        groups=("Trajectories", "Distributions", "Article"),
    )
    assert receipt.article_exported == receipt.article_expected == 22
    folder = receipt.directory / "Article"
    assert {p.name for p in folder.glob("*.tiff")} == {
        "Figure_4.tiff", "Figure_5.tiff", "Figure_6_A.tiff", "Figure_6_B.tiff", "Figure_6_C.tiff",
        "Figure_7_A.tiff", "Figure_7_B.tiff", "Figure_8_A.tiff", "Figure_8_B.tiff",
        "Figure_9_A.tiff", "Figure_9_B.tiff", "Figure_10_A.tiff", "Figure_10_B.tiff",
        "Figure_14.tiff", "Figure_15_A.tiff", "Figure_15_B.tiff", "Figure_15_C.tiff",
        "Figure_11.tiff", "Figure_12_A.tiff", "Figure_12_B.tiff", "Figure_12_C.tiff", "Figure_13.tiff",
    }
    root_manifest = json.loads((receipt.directory / "manifest.json").read_text())
    manifest = json.loads((folder / "manifest.json").read_text())
    by_id = {a.figure_id: a for a in artifacts}
    assert manifest["excluded"] == [1, 2, 3]
    assert manifest["schema"] == "cervical_imu_lab.article_export.v2"
    for row in manifest["figures"]:
        raw = (receipt.directory / row["file"]).read_bytes()
        assert sha256(raw).hexdigest() == row["sha256"]
        with Image.open(BytesIO(raw)) as image:
            assert image.mode == "RGB"
            assert image.info["dpi"] == (300, 300)
            assert image.width == 2125
            assert len(row["components"]) == 1
            assert raw == dict(by_id[row["components"][0]].files)["figure.tiff"]
            assert "placements" not in row
    for name, digest in root_manifest["article"]["sha256"].items():
        assert sha256((receipt.directory / name).read_bytes()).hexdigest() == digest
    for name, digest in receipt.file_hashes:
        from pathlib import Path

        assert sha256(Path(name).read_bytes()).hexdigest() == digest
    assert tuple(artifacts) == original


def test_partial_export_keeps_independent_parts_and_never_renumbers(artwork):
    artifacts, styles = artwork
    artifacts = [a for a in artifacts if a.figure_id != "geometry_trial_scores"]
    article = prepare_article_export(artifacts, styles, Event(), Queue())
    assert article.exported_count == 21
    assert "Article/Figure_6_B.tiff" not in dict(article.files)
    assert "Article/Figure_6_A.tiff" in dict(article.files)
    assert "Article/Figure_6_C.tiff" in dict(article.files)
    assert "Article/Figure_7_A.tiff" in dict(article.files)
    assert article.entries[3]["missing"] == ["geometry_trial_scores"]
    assert article.entries[3]["panel"] == "B"


def test_analysis_export_job_includes_all_article_groups_without_recalculation(
    artwork, tmp_path, monkeypatch
):
    from types import SimpleNamespace

    from cervical_imu_lab.services.scientific_figures import ScientificFigureService
    from cervical_imu_lab.ui import analysis_export_job as job

    artifacts, styles = artwork
    records, frozen, supplementary = [], {}, []
    for artifact in artifacts:
        fid = artifact.figure_id
        if fid.startswith("S"):
            files = tuple(
                (
                    n,
                    json.dumps({"title": fid, "figure_style": styles[fid]}).encode()
                    if n == "specification.json"
                    else b,
                )
                for n, b in artifact.files
            )
            supplementary.append(
                GeneratedFigureArtifact(fid, files, tuple((n, sha256(b).hexdigest()) for n, b in files))
            )
        else:
            records.append(
                (SimpleNamespace(figure_style=styles[fid]), fid, None, SimpleNamespace(sha256=fid))
            )
            frozen[(fid, False)] = artifact

    def unexpected(*args, **kwargs):
        pytest.fail("Article export must not re-render or materialize scientific sources")

    service = ScientificFigureService()
    monkeypatch.setattr(job, "prepare_artifact", unexpected)
    monkeypatch.setattr(service, "figure_data", unexpected)
    monkeypatch.setattr(service, "render", unexpected)
    receipt = job.export_analysis_figures(
        service,
        None,
        records,
        tmp_path,
        Event(),
        SimpleNamespace(source=unexpected),
        Queue(),
        frozen,
        False,
        (),
        supplementary,
    )
    assert receipt.article_exported == receipt.article_expected == 22
    assert {p.name for p in receipt.directory.iterdir() if p.is_dir()} == {
        "Trajectories",
        "Distributions",
        "Repeatability",
        "Geometry",
        "Supplementary",
        "Article",
    }


@pytest.mark.parametrize("style_name", ["Style 1", "Style 2"])
def test_old_titled_artwork_not_misrepresented_as_article(artwork, style_name):
    artifacts, styles = artwork
    styles["S4"] = encode(builtin_styles()[style_name])
    article = prepare_article_export(artifacts, styles, Event(), Queue())
    assert article.exported_count == 21
    assert "title-free" in next(row for row in article.entries if row['components'] == ['S4'])["reason"]


def test_missing_or_damaged_tiff_reported(artwork):
    artifacts, styles = artwork
    last = artifacts[-1]
    artifacts[-1] = GeneratedFigureArtifact(last.figure_id, last.files, ())
    article = prepare_article_export(artifacts, styles, Event(), Queue())
    assert "checksum mismatch" in article.entries[-1]["reason"]
    artifacts[-1] = GeneratedFigureArtifact(last.figure_id, (), ())
    article = prepare_article_export(artifacts, styles, Event(), Queue())
    assert "not generated" in article.entries[-1]["reason"]


def test_cancel_before_assembly(artwork):
    cancel = Event()
    cancel.set()
    with pytest.raises(CancelledError):
        prepare_article_export(*artwork, cancel, Queue())


def test_cancel_during_export_is_atomic(artwork, tmp_path):
    artifacts, styles = artwork
    article = prepare_article_export(artifacts, styles, Event(), Queue())
    cancel = Event()

    class CancelAfterSources:
        def put(self, progress):
            if progress[0] == len(artifacts):
                cancel.set()

    with pytest.raises(CancelledError):
        export_generated(artifacts, tmp_path, cancel, CancelAfterSources(), article=article)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("name", [
    "../bad.tiff", "Article/../bad.tiff", "C:/bad.tiff", "Other/file.tiff",
    "Article/Supplementary/../bad.tiff", "Article/Other/bad.tiff",
    "Article/Supplementary/data.json", "Article/Supplementary/nested/bad.tiff",
])
def test_reject_unsafe_article_paths(artwork, tmp_path, name):
    with pytest.raises(ValueError, match="Article"):
        export_generated(artwork[0], tmp_path, Event(), Queue(), article=ArticleExport(((name, b"bad"),), ()))
    assert list(tmp_path.iterdir()) == []


def test_supplementary_tiff_only_copies_and_manifest(artwork, tmp_path):
    from cervical_imu_lab.services.analysis_grid_blocks import GRID_BLOCKS
    from cervical_imu_lab.services.article_export import SUPPLEMENTARY_FIGURES

    artifacts, styles = artwork
    template = artifacts[0]
    for fid, _ in SUPPLEMENTARY_FIGURES:
        artifacts.append(GeneratedFigureArtifact(fid, template.files, template.checksums))
        styles[fid] = styles[template.figure_id]
    article = prepare_article_export(artifacts, styles, Event(), Queue())
    receipt = export_generated(artifacts, tmp_path, Event(), Queue(), article=article)
    folder = receipt.directory / 'Article' / 'Supplementary'
    assert {p.name for p in folder.iterdir()} == {
        GRID_BLOCKS[fid].tiff_name if fid in GRID_BLOCKS else f'{code}.tiff'
        for fid, code in SUPPLEMENTARY_FIGURES}
    assert len(list(folder.iterdir())) == 12
    assert not (folder / 'A3.tiff').exists() and not (folder / 'A5.tiff').exists()
    assert all(p.read_bytes() == dict(template.files)['figure.tiff'] for p in folder.iterdir())
    assert receipt.article_exported == receipt.article_expected == 22
    manifest = json.loads((folder.parent / 'manifest.json').read_bytes())
    assert all(row['status'] == 'exported' for row in manifest['supplementary'])
    root = json.loads((receipt.directory / 'manifest.json').read_bytes())
    for row in manifest['supplementary']:
        assert root['article']['sha256'][row['file']] == row['sha256']
        assert sha256((receipt.directory / row['file']).read_bytes()).hexdigest() == row['sha256']


def test_supplementary_missing_and_stale_preserve_suffixes(artwork):
    from cervical_imu_lab.services.analysis_grid_blocks import GRID_BLOCKS
    from cervical_imu_lab.services.article_export import SUPPLEMENTARY_FIGURES

    artifacts, styles = artwork
    template = artifacts[0]
    for fid, _ in SUPPLEMENTARY_FIGURES:
        if fid.endswith('_block_2'):
            continue
        artifacts.append(GeneratedFigureArtifact(fid, template.files, template.checksums))
        styles[fid] = styles[template.figure_id]
    styles['comparison_angle_grid_block_3'] = encode(builtin_styles()['Style 2'])
    article = prepare_article_export(artifacts, styles, Event(), Queue())
    files = dict(article.files)
    paths = {i: 'Article/Supplementary/' + GRID_BLOCKS[f'comparison_angle_grid_block_{i}'].tiff_name
             for i in range(1, 5)}
    assert paths[1] in files
    assert paths[2] not in files
    assert paths[3] not in files
    assert paths[4] in files
    manifest = json.loads(files['Article/manifest.json'])
    stale = next(r for r in manifest['supplementary'] if r['code'] == 'S3')
    assert 'title-free' in stale['reason']


def test_style_title_policy_validated_and_custom_reenable():
    from matplotlib.figure import Figure

    from cervical_imu_lab.services.analysis_styles import apply_profile

    profile = builtin_styles()["Style 3"]
    assert all(c["show_title"] is False for c in profile["figures"].values())
    profile["figures"]["S1"]["panels"] = ["Panel title"]
    fig = Figure()
    fig.add_subplot().set_title("Panel title")
    fig._analysis_figure_id = "S1"
    for visible in (False, True):
        profile["figures"]["S1"]["show_title"] = visible
        fig._analysis_style = encode(profile)
        apply_profile(fig)
        assert fig._suptitle.get_visible() is visible
        assert fig.axes[0].get_title() == "Panel title"
    profile["figures"]["S1"]["show_title"] = "no"
    with pytest.raises(ValueError, match="show_title"):
        encode(profile)
