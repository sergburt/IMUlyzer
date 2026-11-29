"""All catalogue tabs, including Geometry, must survive session preflight/reopen."""
# ruff: noqa: F811

from copy import deepcopy
from hashlib import sha256

import numpy as np
import pytest
from test_session_bindings import result, windows  # noqa: F401

from cervical_imu_lab.persistence.session_store import SessionStore
from cervical_imu_lab.services.analysis_catalogue import FIGURE_HOMES, GEOMETRY_FIGURES
from cervical_imu_lab.ui.session_bindings import (
    PreparedWorkspace,
    _preflight_consolidated_state,
    capture_workspace,
    preflight_workspace,
    restore_workspace,
)
from cervical_imu_lab.ui.session_widget_state import blocked_tree


def analysis_domain(view, figure):
    return {"consolidated_views": {"analysis": {
        "schema": "cervical_imu_lab.analysis_workspace.v1",
        "view": view, "mode": "scientific",
        "cohort_trial_ids": [], "visible_trial_ids": [],
        "figure_choices": {view: figure},
    }}}


@pytest.mark.parametrize("figure", GEOMETRY_FIGURES)
def test_every_geometry_figure_passes_session_preflight(figure):
    domain = analysis_domain("geometry", figure)
    original = deepcopy(domain)
    _preflight_consolidated_state(domain)
    assert domain == original


def test_unknown_view_and_figure_still_rejected():
    with pytest.raises(ValueError, match="Unknown Analysis view"):
        _preflight_consolidated_state(analysis_domain("unknown", "geometry_location_scores"))
    with pytest.raises(ValueError, match="Unknown saved Analysis figure"):
        _preflight_consolidated_state(analysis_domain("geometry", "unknown"))


@pytest.mark.parametrize("home", FIGURE_HOMES)
def test_catalogue_tab_save_and_reopen_without_recalculation(windows, result, tmp_path, home):
    source = windows()
    source.ledger.commit(result)
    source.current_result = result
    source.analysis_workspace.register_result(result, select=True)
    source.analysis_workspace.open_view(home)
    # Reproduce the failing session's Geometry selection (A36), not just the default A32.
    figure_id = "geometry_location_scores" if home == "geometry" else FIGURE_HOMES[home][0]
    combo = source.analysis_workspace.figure_combo
    combo.setCurrentIndex(combo.findData(figure_id))
    source.analysis_workspace.view_mode.setCurrentIndex(
        source.analysis_workspace.view_mode.findData("scientific"))
    store = SessionStore(tmp_path / "roundtrip-library")
    record = store.create_session("Geometry restoration regression")
    payload = {}

    def capture(root):
        payload.update(capture_workspace(source, root))

    store.save_snapshot(record["session_id"], payload, capture, expected_revision=0)
    loaded, root, saved_record = store.load_snapshot(record["session_id"])
    assert saved_record["revision"] == 1
    assert loaded["domain"]["consolidated_views"]["analysis"]["view"] == home
    files_before = {p.relative_to(root): sha256(p.read_bytes()).hexdigest()
                    for p in root.rglob("*") if p.is_file()}
    prepared = PreparedWorkspace()
    preflight_workspace(loaded, root, prepared=prepared)
    prepared.verify_files()
    target = windows()
    target.adapter.compute = lambda *_: pytest.fail("Reopening must not recompute results")
    with blocked_tree(target):
        restore_workspace(target, loaded, root, prepared=prepared)
    assert target.analysis_workspace.current_view == home
    assert target.analysis_workspace.selected_figure_id == figure_id
    assert target.analysis_workspace.result.run_id == result.run_id
    assert target.analysis_workspace._canvas is None
    np.testing.assert_array_equal(target.current_result.positions, result.positions)
    files_after = {p.relative_to(root): sha256(p.read_bytes()).hexdigest()
                   for p in root.rglob("*") if p.is_file()}
    assert files_before == files_after
