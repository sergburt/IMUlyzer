"""Analysis export reuses enabled figures and leaves live canvases untouched."""

import json
from hashlib import sha256

import pytest
from test_analysis_workspace import source, workspace  # noqa: F401


def test_style2_export_folders_use_frozen_titles(source, tmp_path, monkeypatch):  # noqa: F811
    from dataclasses import replace
    from queue import Queue
    from threading import Event
    from types import SimpleNamespace

    from cervical_imu_lab.services.analysis_selection import make_analysis_specification
    from cervical_imu_lab.services.analysis_styles import builtin_styles, encode
    from cervical_imu_lab.services.generated_figure_artifact import GeneratedFigureArtifact
    from cervical_imu_lab.services.preview_snapshot import PreviewCache
    from cervical_imu_lab.services.scientific_figures import ScientificFigureService
    from cervical_imu_lab.ui import analysis_export_job as job

    style = encode(builtin_styles()["Style 2"])
    analysis = replace(make_analysis_specification(source), figure_style=style)
    records = [(analysis, "comparison_angle_phase", None, SimpleNamespace(sha256="a1"))]

    def artifact(fid, spec):
        files = (("specification.json", json.dumps(spec).encode()), ("data.json", b'{"value":7}'))
        return GeneratedFigureArtifact(fid, files, tuple((n, sha256(b).hexdigest()) for n, b in files))

    a1 = artifact("comparison_angle_phase", {})
    s1 = artifact("S1", {"title": "Parameter sensitivity of external angle change", "figure_style": style})
    monkeypatch.setattr(job, "prepare_artifact", lambda *a, **kw: pytest.fail("Must copy immutable bytes"))
    receipt = job.export_analysis_figures(
        ScientificFigureService(), source, records, tmp_path, Event(), PreviewCache(), Queue(),
        {("a1", False): a1}, False, (), (s1,),
    )
    manifest = json.loads((receipt.directory / "manifest.json").read_text(encoding="utf-8"))
    assert [r["directory"] for r in manifest["figures"]] == [
        "Trajectories/A1 · External angle trajectories",
        "Supplementary/S1 · Parameter sensitivity of external angle change",
    ]
    for row in manifest["figures"]:
        assert (receipt.directory / row["directory"] / "data.json").read_bytes() == b'{"value":7}'


def test_export_title_sanitizes_path_characters():
    from cervical_imu_lab.services.analysis_figure_labels import export_figure_folder
    from cervical_imu_lab.services.analysis_styles import builtin_styles, encode

    style = builtin_styles()["Style 2"]
    style["figures"]["S1"]["title"] = 'Custom: A/B \\ C?'
    assert export_figure_folder("S1", "Ignored", encode(style)) == 'S1 · Custom– A–B – C–'


def test_export_routes_every_catalogue_figure_without_regenerating(source, tmp_path, monkeypatch):  # noqa: F811
    from queue import Queue
    from threading import Event
    from types import SimpleNamespace

    from cervical_imu_lab.services.analysis_catalogue import FIGURE_HOMES
    from cervical_imu_lab.services.analysis_selection import make_analysis_specification
    from cervical_imu_lab.services.generated_figure_artifact import GeneratedFigureArtifact
    from cervical_imu_lab.services.preview_snapshot import PreviewCache
    from cervical_imu_lab.services.scientific_figures import ScientificFigureService
    from cervical_imu_lab.ui import analysis_export_job as job

    service = ScientificFigureService()
    analysis = make_analysis_specification(source)
    records, artifacts = [], {}
    for figures in FIGURE_HOMES.values():
        for figure_id in figures:
            records.append((analysis, figure_id, None, SimpleNamespace(sha256=figure_id)))
            content = json.dumps({"figure_id": figure_id}).encode()
            artifacts[(figure_id, False)] = GeneratedFigureArtifact(
                figure_id, (("data.json", content),), (("data.json", sha256(content).hexdigest()),)
            )

    def unexpected(*args, **kwargs):
        pytest.fail("Cached export regenerated figure assets or data")

    monkeypatch.setattr(job, "prepare_artifact", unexpected)
    monkeypatch.setattr(service, "render", unexpected)
    monkeypatch.setattr(service, "figure_data", unexpected)
    receipt = job.export_analysis_figures(
        service, source, records, tmp_path, Event(), PreviewCache(), Queue(), artifacts, False, ()
    )
    manifest = json.loads((receipt.directory / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["figures"]) == len(records)
    expected_groups = {
        "explore": "Trajectories", "distributions": "Distributions",
        "repeatability": "Repeatability", "geometry": "Geometry",
    }
    assert set(FIGURE_HOMES) == set(expected_groups)
    for entry in manifest["figures"]:
        from cervical_imu_lab.services.analysis_grid_blocks import GRID_BLOCKS

        home = next(home for home, ids in FIGURE_HOMES.items() if entry["figure_id"] in ids)
        folder = receipt.directory / entry["directory"]
        assert folder.parent.name == ("Supplementary" if entry["figure_id"] in GRID_BLOCKS
                                      else expected_groups[home])
        if entry["figure_id"] in GRID_BLOCKS:
            assert folder.name.startswith(GRID_BLOCKS[entry["figure_id"]].supplementary_code + " · ")
            assert not folder.name.startswith(("A3.", "A5."))
        assert sha256((folder / "data.json").read_bytes()).hexdigest() == entry["sha256"]["data.json"]


def test_button_placement_and_nothing_generated(workspace, source, tmp_path):  # noqa: F811
    row = workspace.shared_toolbar.layout().itemAt(0).layout()
    assert row.indexOf(workspace.export_all_button) + 1 == row.indexOf(workspace.export_selected_button)
    workspace.register_result(source, select=True)
    assert not workspace.export_all_figures(directory=tmp_path)
    assert "Generate enabled figures" in workspace.figure_message.text()
    assert not list(tmp_path.iterdir())


def test_export_cached_figure_formats_hashes_and_second_export_reuses_bytes(
    workspace,  # noqa: F811
    source,  # noqa: F811
    tmp_path,
    qtbot,
    monkeypatch,  # noqa: F811
):
    workspace.register_result(source, select=True)
    assert workspace.refresh_scientific_preview(), workspace.figure_message.text()
    original = workspace._canvas.figure
    original.axes[0].set_xlim(20, 40)
    received = []
    workspace.exportCompleted.connect(received.append)
    monkeypatch.setattr(workspace.service, "render", lambda *a, **k: pytest.fail("Export regenerated figure"))
    assert workspace.export_all_figures(directory=tmp_path)
    assert not workspace.export_all_figures(directory=tmp_path)
    qtbot.waitUntil(lambda: workspace._preview_future is None, timeout=30000)
    assert len(received) == 1, workspace.figure_message.text()
    receipt = received[0]
    manifest = json.loads((receipt.directory / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["figures"]) == 1
    from cervical_imu_lab.services.analysis_catalogue import DEFAULT_FIGURES
    assert len(manifest["skipped"]) == len(DEFAULT_FIGURES) - 1 + 4
    assert receipt.directory.name.startswith("Analysis export — ")
    assert {"Trajectories", "Distributions", "Repeatability", "Geometry"} <= {
        p.name for p in receipt.directory.iterdir() if p.is_dir()
    }
    figure_folder = receipt.directory / manifest["figures"][0]["directory"]
    assert figure_folder.parent.name == "Trajectories"
    assert (
        figure_folder.name
        == "A1 \u00b7 External angle per phase \u00b7 IMU and Video \u00b7 flexion \u2013 extension"
    )
    files = {p.name for p in receipt.files}
    assert {"figure.png", "figure.svg", "figure.pdf", "data.json", "specification.json"} <= files
    for name, digest in manifest["figures"][0]["sha256"].items():
        assert sha256((figure_folder / name).read_bytes()).hexdigest() == digest
    spec = json.loads((figure_folder / "specification.json").read_text(encoding="utf-8"))
    assert spec["view_state"]["axes"][0]["xlim"] == [0, 100]
    assert original.axes[0].get_xlim() == (20, 40)
    assert workspace._canvas.figure is original
    import cervical_imu_lab.ui.analysis_export_job as job

    monkeypatch.setattr(job, "prepare_artifact", lambda *a, **k: pytest.fail("Reformatted cached assets"))
    monkeypatch.setattr(workspace.service, "figure_data", lambda *a, **k: pytest.fail("Recomputed plot data"))
    assert workspace.export_all_figures(directory=tmp_path)
    qtbot.waitUntil(lambda: workspace._preview_future is None, timeout=30000)
    assert len(received) == 2, workspace.figure_message.text()
    assert received[0].directory != received[1].directory
    assert workspace.export_all_button.isEnabled()


def test_disabled_and_changed_selection_are_not_exported(workspace, source, tmp_path):  # noqa: F811
    workspace.register_result(source, select=True)
    assert workspace.refresh_scientific_preview(), workspace.figure_message.text()
    workspace.figure_selector.set_all_checked(False)
    assert not workspace.export_all_figures(directory=tmp_path)
    workspace.figure_selector.set_all_checked(True)
    workspace.set_selection(tuple(source.trial_series)[:1])
    assert not workspace.export_all_figures(directory=tmp_path)
    assert not list(tmp_path.iterdir())


def test_export_failure_preserves_ready_figures_and_restores_controls(
    workspace,  # noqa: F811
    source,  # noqa: F811
    tmp_path,
    qtbot,
    monkeypatch,  # noqa: F811
):
    import cervical_imu_lab.ui.analysis_export_job as job

    workspace.register_result(source, select=True)
    assert workspace.refresh_scientific_preview(), workspace.figure_message.text()
    original = workspace._canvas.figure

    def fail(*args, **kwargs):
        raise OSError("Destination unavailable")

    monkeypatch.setattr(job, "export_generated", fail)
    assert workspace.export_all_figures(directory=tmp_path)
    qtbot.waitUntil(lambda: workspace._preview_future is None, timeout=30000)
    assert "Export failed" in workspace.figure_message.text()
    assert workspace._canvas.figure is original
    assert workspace.export_all_button.isEnabled()
    assert workspace.generate_all_button.isEnabled()


@pytest.mark.parametrize("folder", ["../outside", "C:/outside", "bad:name"])
def test_export_layout_rejects_unsafe_paths(tmp_path, folder):
    from queue import Queue
    from threading import Event

    from cervical_imu_lab.services.generated_figure_artifact import GeneratedFigureArtifact, export_generated

    artifact = GeneratedFigureArtifact("example", (("data.json", b"{}"),), ())
    with pytest.raises(ValueError, match="folder"):
        export_generated([artifact], tmp_path, Event(), Queue(), folder_names=[folder])
    assert not list(tmp_path.iterdir())


def test_selected_export_preserves_default_and_current_views_without_mutating_preview(
    workspace, source, tmp_path, qtbot, monkeypatch  # noqa: F811
):
    workspace.register_result(source, select=True)
    assert workspace.refresh_scientific_preview(), workspace.figure_message.text()
    original = workspace._canvas.figure
    original.axes[0].set_xlim(20, 40)
    receipts = []
    workspace.exportCompleted.connect(receipts.append)
    monkeypatch.setattr(workspace.service, "render",
                        lambda *a, **k: pytest.fail("Selected export regenerated figure"))
    for current, expected in ((False, [0, 100]), (True, [20, 40]), (False, [0, 100])):
        assert workspace.export_selected_figure(directory=tmp_path, use_current_view=current)
        qtbot.waitUntil(lambda: workspace._preview_future is None, timeout=30000)
        assert len(receipts), workspace.figure_message.text()
        receipt = receipts[-1]
        manifest = json.loads((receipt.directory / "manifest.json").read_text(encoding="utf-8"))
        assert len(manifest["figures"]) == 1
        folder = receipt.directory / manifest["figures"][0]["directory"]
        spec = json.loads((folder / "specification.json").read_text(encoding="utf-8"))
        assert spec["view_state"]["axes"][0]["xlim"] == expected
        assert original.axes[0].get_xlim() == (20, 40)
        assert workspace._canvas.figure is original
    assert len(receipts) == 3
    assert len({receipt.directory for receipt in receipts}) == 3
