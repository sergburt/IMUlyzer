"""Independent trial/evidence snapshot invalidation tests with execution forbidden."""

from copy import deepcopy

import pytest
from test_imu_comparison_dropdowns import _Adapter
from test_methods_redesign_acceptance_evidence import CONFIG, SESSION, SOURCES, _build, _store

from cervical_imu_lab.estimation.comparison_specs import ScopeKind, StaticCalibrationSource
from cervical_imu_lab.services.calibration_review import edit_review
from cervical_imu_lab.services.models import TrialRecord
from cervical_imu_lab.ui.imu_comparison_workspace import ImuComparisonWorkspace


@pytest.fixture
def scoped(qtbot, monkeypatch):
    hashes = dict(SOURCES)
    context = {"session_id": SESSION, "included_trial_ids": tuple(SOURCES), "source_hashes": hashes,
               "configuration_sha256": CONFIG}
    adapter = _Adapter()
    monkeypatch.setattr(adapter, "comparison_source_digests",
                        lambda ids: {f"trial:{identity}": hashes[identity] for identity in ids})
    monkeypatch.setattr(adapter, "comparison_execution_adapter",
                        lambda **_: pytest.fail("Invalid or read-only setup dispatched execution"))
    tab = ImuComparisonWorkspace(adapter=adapter, trials=tuple(
        TrialRecord(identity, "E1", "E-to-F", 2., 100.) for identity in SOURCES))
    qtbot.addWidget(tab)
    reviews = _store()

    def validate(snapshot):
        fresh = _build(reviews, trial_ids=snapshot.trial_ids)
        return [] if fresh.snapshot_sha256 == snapshot.snapshot_sha256 else ["Review changed"]

    tab.bind_session_evidence(
        context_provider=lambda: context,
        review_provider=lambda ids: _build(reviews, trial_ids=ids), review_validator=validate,
    )
    yield tab, context, hashes, reviews
    tab.shutdown()


def _select(combo, value):
    index = combo.findData(str(value))
    assert index >= 0
    combo.setCurrentIndex(index)


def test_active_trial_change_requires_explicit_snapshot_refresh(scoped):
    tab, _, _, _ = scoped
    tab.lock_button.click()
    checked = tab._manifest
    assert checked is not None
    before = tab._selected_trial_ids()
    tab.set_active_trial("E1_2")
    assert tab._selected_trial_ids() == before == ("E1_1",)
    assert tab._manifest is checked
    tab.refresh_trials_button.click()
    assert tab._selected_trial_ids() == ("E1_2",)
    assert tab._manifest is None


def test_data_qc_snapshot_stays_frozen_until_explicit_refresh(scoped):
    tab, context, _, _ = scoped
    _select(tab.scope_combo, "data_qc_included")
    expected = deepcopy(tab.capture_methods_state())
    context["included_trial_ids"] = ("E1_2",)
    tab.set_active_trial("E1_2")
    tab.trial_filter.setText("E1_2")
    assert tab._selected_trial_ids() == tuple(expected["trial_ids"]) == tuple(SOURCES)
    assert tab.capture_methods_state()["trial_sources"] == expected["trial_sources"]
    tab.refresh_trials_button.click()
    assert tab._selected_trial_ids() == ("E1_2",)


def test_filter_only_changes_visibility_and_bulk_clear_only_visible_rows(scoped):
    tab, _, _, _ = scoped
    _select(tab.scope_combo, ScopeKind.COMPLETE_CORPUS)
    tab.trial_filter.setText("E1_2")
    assert tab._selected_trial_ids() == tuple(SOURCES)
    tab._select_visible_trials(False)
    assert tab._selected_trial_ids() == ("E1_1",)
    assert tab.scope_combo.currentData() == ScopeKind.EXPLICIT_TRIALS


def test_changed_source_after_check_blocks_run_without_automatic_replacement(scoped):
    tab, _, hashes, _ = scoped
    _select(tab.scope_combo, ScopeKind.COMPLETE_CORPUS)
    tab.lock_button.click()
    assert tab._manifest is not None
    snapshot = dict(tab._trial_source_snapshot)
    hashes["E1_2"] = "f" * 64
    tab.run_button.click()
    assert tab._manifest is None
    assert not tab.run_button.isEnabled()
    assert "source changed" in tab.preflight_label.text()
    assert tab._trial_source_snapshot == snapshot
    assert tab._selected_trial_ids() == tuple(SOURCES)


def test_review_change_after_check_blocks_run_and_retains_original_evidence(scoped):
    tab, _, _, reviews = scoped
    _select(tab.scope_combo, ScopeKind.COMPLETE_CORPUS)
    tab._use_session_reviews()
    _select(tab.static_combo, StaticCalibrationSource.INVESTIGATOR_REVIEWED)
    tab.lock_button.click()
    assert tab._manifest is not None, tab.preflight_label.text()
    frozen = tab._session_evidence_snapshot
    original = frozen.to_dict()
    review = frozen.receipts[-1].review
    reviews.set(edit_review(review, window_s=(0.2, 1.0)))
    tab.run_button.click()
    assert tab._manifest is None
    assert not tab.run_button.isEnabled()
    assert tab._session_evidence_snapshot.to_dict() == original
    assert tab._session_evidence_snapshot is frozen
