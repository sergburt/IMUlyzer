"""Small harness tests; production sidecar algorithms are not replaced."""

import importlib.util
from pathlib import Path

import numpy as np


def benchmark_module():
    script = Path(__file__).parents[1] / "scripts" / "benchmark_active_sidecar_scaling.py"
    spec = importlib.util.spec_from_file_location("active_sidecar_benchmark", script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sidecar_fixture_roundtrip_reports_all_field_and_missingness_equality(tmp_path):
    module = benchmark_module()
    expected = module.create_fixture(tmp_path, frames=12, levels=1)
    result = module.read_fixture(tmp_path)
    assert expected["triangles"] == 48
    assert expected["missing_observations"] == expected["unavailable_pairs"] == 4
    assert not result["os_cold_cache_measured"]
    assert not result["qt_canvas_restore_measured"]
    assert result["mesh_origin"] == "analytical_fallback_not_step_geometry"
    assert len(result["passes"]) == 2
    for row in result["passes"]:
        assert row["all_values_missingness_settings_provenance_equal"]
        assert row["load_plus_provider_s"] >= row["load_s"] > 0
        assert row["archive_mesh_io_manifest_finalization_s"] >= 0
        assert len(row["components_s"]) == 5


def test_fingerprint_includes_dtype_missingness_and_optional_provenance():
    module = benchmark_module()
    first = {"values": np.array([1., np.nan], dtype=np.float32), "provenance": {"units": "mm"}}
    assert module.fingerprint(first) == module.fingerprint(first)
    assert module.fingerprint(first) != module.fingerprint({
        **first, "values": first["values"].astype(np.float64)})
    assert module.fingerprint(first) != module.fingerprint({**first, "provenance": {"units": "px"}})
    assert module.fingerprint(first) != module.fingerprint({**first, "values": np.array([1., 0.])})
