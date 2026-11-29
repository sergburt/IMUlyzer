"""Private-workflow appearance and cross-workspace exact artwork reuse."""

import numpy as np
import pytest
from matplotlib.figure import Figure
from test_analysis_workspace import source, workspace  # noqa: F401

from cervical_imu_lab.services import figure_presentation, rendered_figure_cache
from cervical_imu_lab.services.analysis_selection import result_semantic_sha256
from cervical_imu_lab.services.scientific_figures import PublicationExportMode


def test_artwork_is_private_and_force_bypasses_cache():
    calls = []

    def build():
        calls.append(1)
        figure = Figure()
        figure.subplots().plot([0, 1], [2, np.nan])
        return figure

    key = ("test-private-clones", object())
    first = rendered_figure_cache.render_cached(key, build)
    first.axes[0].set_xlim(10, 20)
    second = rendered_figure_cache.render_cached(key, build)
    assert first is not second
    assert second.axes[0].get_xlim() != first.axes[0].get_xlim()
    assert len(calls) == 1
    with rendered_figure_cache.force_figure_rendering():
        third = rendered_figure_cache.render_cached(key, build)
    assert len(calls) == 2 and not third._shared_render_reused
    np.testing.assert_equal(second.axes[0].lines[0].get_ydata(), [2, np.nan])




def test_metadata_hidden_and_reversible_without_changing_science(workspace, source, monkeypatch):  # noqa: F811
    workspace.register_result(source, select=True)
    assert workspace.refresh_scientific_preview()
    from test_stage14_publication import _specification
    spec = _specification(workspace.service, source)
    digest = result_semantic_sha256(source)
    plain = workspace.service.render(source, spec)
    assert not any("DIAGNOSTIC" in text.get_text() for text in plain.texts)
    with monkeypatch.context() as enabled:
        enabled.setattr(figure_presentation, "SHOW_FIGURE_METADATA", True)
        labelled = workspace.service.render(source, spec)
        assert any("DIAGNOSTIC" in text.get_text() for text in labelled.texts)
    assert result_semantic_sha256(source) == digest
    for a, b in zip(plain.axes[0].lines, labelled.axes[0].lines, strict=True):
        np.testing.assert_equal(a.get_xydata(), b.get_xydata())
    # A retired release-gate mode cannot grant approval via a rendering request.
    with pytest.raises(PermissionError, match="diagnostic export only"):
        workspace.service.render(source, spec, mode=PublicationExportMode.CLEAN)
