"""Scaled mapping gates, exact RUN snapshots, and view-only sensor labels."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from test_video_geometry_integration import PHYSIOLOGICAL_CENTERS, WORKBOOK_PATH

from cervical_imu_lab.estimation.geometry_providers import (
    VideoHolderGeometryProvider,
    WorkbookGeometryProvider,
)
from cervical_imu_lab.services.processing_geometry import (
    capture_geometry,
    restore_geometry,
    validate_video_mapping,
)
from cervical_imu_lab.ui.plotting import ChainSeries, ScientificPlotWidget
from cervical_imu_lab.ui.processing_geometry import ProcessingGeometryControls


def mapping_provider(**updates):
    # Test fixture only: these identities do not represent a scientific video measurement.
    metadata = dict(source_video_sha256="a" * 64, annotation_sha256="b" * 64,
                    holder_profile_sha256="c" * 64,
                    profile={"edge_height_mm": 10, "dimensions_verified": True},
                    reference_frame=0, reference_timestamp_s=0., reference_posture="extension",
                    reference_trial="E1_1",
                    reference_timing={"trial_id": "E1_1", "scale": 1., "offset_s": 0.,
                                      "method": "test_manual"},
                    extension_reference_investigator_confirmed=True)
    metadata.update(updates)
    return VideoHolderGeometryProvider.from_centers_mm(PHYSIOLOGICAL_CENTERS, source_metadata=metadata)


class GeometryAdapter:
    def __init__(self):
        self.provider = WorkbookGeometryProvider(WORKBOOK_PATH)

    def get_geometry_provider(self):
        return self.provider

    def set_geometry_provider(self, provider):
        self.provider = provider

    def reset_geometry_provider(self):
        self.provider = WorkbookGeometryProvider(WORKBOOK_PATH)

    def current_geometry_metadata(self):
        return self.provider.describe()


@pytest.mark.parametrize("updates", [
    {"profile": {"edge_height_mm": 0, "dimensions_verified": True}},
    {"profile": {"edge_height_mm": 10, "dimensions_verified": False}},
    {"annotation_sha256": ""}, {"reference_timestamp_s": -1},
])
def test_video_mapping_requires_scale_and_reference_provenance(updates):
    with pytest.raises(ValueError):
        validate_video_mapping(mapping_provider(**updates))


def test_snapshot_restores_exact_coordinates_distances_source_and_digest():
    provider = mapping_provider()
    snapshot = capture_geometry(provider)
    restored = restore_geometry(snapshot)
    validate_video_mapping(restored)
    assert restored.cache_identity == provider.cache_identity
    assert restored.get_geometry() == provider.get_geometry()
    assert restored.source_hashes() == provider.source_hashes()
    with pytest.raises(TypeError):
        restored.metadata["profile"]["edge_height_mm"] = 99
    description = restored.describe()
    description["profile"]["edge_height_mm"] = 99
    assert restored.describe()["profile"]["edge_height_mm"] == 10
    altered = deepcopy(snapshot)
    altered["geometry"]["coordinates"][0]["x_mm"] += 1
    with pytest.raises(ValueError, match="digest mismatch"):
        restore_geometry(altered)


def test_mapping_does_not_require_extension_posture():
    provider = mapping_provider(reference_posture="unknown", extension_reference_investigator_confirmed=False)
    assert validate_video_mapping(provider) is provider


def test_selector_offers_valid_mapping_without_applying_until_selected_and_roundtrips(qtbot):
    adapter = GeometryAdapter()
    controls = ProcessingGeometryControls()
    qtbot.addWidget(controls)
    controls.bind(adapter, None)
    assert controls.source.currentText() == "Workbook coordinates"
    assert not controls.source.model().item(1).isEnabled()
    provider = mapping_provider()
    controls.video = SimpleNamespace(video_geometry_provider=lambda: provider)
    controls.refresh(offer_draft=True)
    assert controls.source.model().item(1).isEnabled()
    assert adapter.provider.source_kind == "workbook"
    with qtbot.waitSignal(controls.changed):
        controls.source.setCurrentIndex(1)
    snapshot = controls.request_snapshot()
    assert snapshot["source_kind"] == "video_holder_geometry"
    assert adapter.provider.cache_identity == provider.cache_identity
    controls.source.setCurrentIndex(0)
    assert adapter.provider.source_kind == "workbook"
    assert restore_geometry(snapshot).get_geometry() == provider.get_geometry()
    assert (restore_geometry(snapshot).describe()["initialization_policy"] ==
            "tracked_at_aligned_segment_start")
    saved_mapping = controls.capture_available()
    cold = ProcessingGeometryControls()
    qtbot.addWidget(cold)
    cold.bind(GeometryAdapter(), None)
    cold.restore_available(saved_mapping)
    assert cold.source.model().item(1).isEnabled()
    cold.source.setCurrentIndex(1)
    assert cold.request_snapshot() == snapshot
    cold.source.setCurrentIndex(0)
    cold.restore_available(None)
    assert not cold.source.model().item(1).isEnabled()


@pytest.mark.parametrize("backend", ["pyqtgraph", "matplotlib"])
def test_sensor_node_names_render_in_exact_array_order_and_clear(qtbot, monkeypatch, backend):
    import cervical_imu_lab.ui.plotting as plotting

    if backend == "matplotlib":
        monkeypatch.setattr(plotting, "_PG_AVAILABLE", False)
    plot = ScientificPlotWidget(legend_above=True)
    qtbot.addWidget(plot)
    points = np.array([[0., 0.], [2., 20.], [3., 40.]])
    plot.set_chains([ChainSeries(points, "test", "#0F766E", sensor_names=("S8", "S7", "S6"))])
    if backend == "pyqtgraph":
        labels = [item.toPlainText() for item in plot._plot.getPlotItem().items
                  if isinstance(item, plotting.pg.TextItem)]
    else:
        labels = [item.get_text() for item in plot._axes.texts]
    assert labels == ["S8", "S7", "S6"]
    plot.set_chains([ChainSeries(points, "test", "#0F766E")])
    if backend == "pyqtgraph":
        assert not any(isinstance(item, plotting.pg.TextItem) for item in plot._plot.getPlotItem().items)
    else:
        assert not plot._axes.texts
