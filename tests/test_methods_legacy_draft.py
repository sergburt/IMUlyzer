"""Explicit legacy draft intent; never derive it from a displayed execution."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
from PySide6.QtCore import Qt
from test_imu_comparison_dropdowns import _Adapter

from cervical_imu_lab.estimation.comparison_specs import ComparisonFamily, ScopeKind
from cervical_imu_lab.services.models import TrialRecord
from cervical_imu_lab.ui.imu_comparison_workspace import ImuComparisonWorkspace
from cervical_imu_lab.ui.methods_session import migrate_legacy_methods_view, restore_methods_view
from cervical_imu_lab.ui.session_widget_state import capture_controls


@pytest.fixture
def legacy(qtbot):
    tab = ImuComparisonWorkspace(
        adapter=_Adapter(),
        trials=(
            TrialRecord("E1_1", "E1", "E-to-F", 2.0, 100.0),
            TrialRecord("E1_2", "E1", "E-to-F", 2.0, 100.0),
        ),
    )
    qtbot.addWidget(tab)
    tab.comparator_list.item(1).setCheckState(Qt.CheckState.Unchecked)
    tab.lock_button.click()
    assert tab._manifest is not None
    settings = capture_controls(tab)
    # Legacy comparator list is preserved today as a compatibility mirror.
    assert "checked" in settings["comparator_list"]
    payload = {
        "settings": {"imu_comparison": settings},
        "domain": {
            "comparison_manifest": tab._manifest.to_dict(),
        },
    }
    window = SimpleNamespace(imu_comparison_tab=tab, _session_comparison_results={})
    yield window, payload
    tab.shutdown()


def test_legacy_scope_and_variant_intent_migrate_without_current_trial_fallback(legacy):
    window, payload = legacy
    tab = window.imu_comparison_tab
    sources = {item.name: item.sha256 for item in tab._manifest.sources}
    tab.set_active_trial("E1_2")
    migrate_legacy_methods_view(window, payload)
    state = tab.capture_methods_state()
    assert state["trial_ids"] == ["E1_1"]
    assert state["trial_sources"] == {"E1_1": sources["trial:E1_1"]}
    assert len(state["variant_selections"][state["family"]]) == 2
    assert state["legacy_intent"] == payload["settings"]["imu_comparison"]
    assert tab._manifest is None and not tab.run_button.isEnabled()
    restore_methods_view(window, deepcopy(state))
    assert tab.capture_methods_state() == state


def test_legacy_changed_scope_keeps_missing_revision_instead_of_using_current_hash(legacy):
    window, payload = legacy
    controls = payload["settings"]["imu_comparison"]
    controls["scope_combo"]["data"] = str(ScopeKind.EXPLICIT_TRIALS)
    controls["scope_detail_combo"]["data"] = ["E1_2", "missing-trial"]
    warnings = migrate_legacy_methods_view(window, payload)
    state = window.imu_comparison_tab.capture_methods_state()
    assert state["trial_ids"] == ["E1_2", "missing-trial"]
    assert state["trial_sources"] == {"E1_2": "", "missing-trial": ""}
    assert any("source revision" in item for item in warnings)


def test_ambiguous_legacy_scope_and_rows_remain_unexecutable_and_inspectable(legacy):
    window, payload = legacy
    controls = payload["settings"]["imu_comparison"]
    controls.pop("scope_detail_combo")
    controls["comparator_list"]["checked"] = [[999, 2]]
    warnings = migrate_legacy_methods_view(window, payload)
    state = window.imu_comparison_tab.capture_methods_state()
    assert state["trial_ids"] == []
    assert state["variant_selections"][state["family"]] == ()
    assert state["legacy_intent"] == controls
    assert any("ambiguous" in item for item in warnings)


def test_legacy_grid_is_not_converted_to_a_subset(legacy):
    window, payload = legacy
    controls = payload["settings"]["imu_comparison"]
    controls["family_combo"]["data"] = str(ComparisonFamily.FIXED_PARAMETER_GRID)
    migrate_legacy_methods_view(window, payload)
    tab = window.imu_comparison_tab
    assert len(tab._effective_study().selected_variants) == 27
    assert tab.capture_methods_state()["trial_sources"] == {"E1_1": ""}
    assert tab._manifest is None


@pytest.mark.parametrize("receipt", ["not-a-hash", None, 123, "A" * 64])
def test_sessions_rejects_malformed_optional_publication_execution_receipt(receipt):
    from cervical_imu_lab.ui.session_bindings import _preflight_consolidated_state

    domain = {
        "consolidated_views": {
            "publication": {
                "schema": 2,
                "presets": {
                    "IMU-C1": {
                        "comparison_ref": {
                            "kind": "comparison",
                            "id": "retained-study",
                            "sha256": "a" * 64,
                            "execution_sha256": receipt,
                        }
                    },
                },
            }
        }
    }
    with pytest.raises(ValueError, match="digest"):
        _preflight_consolidated_state(domain)


def test_methods_template_rejects_executed_evidence_but_preserves_unchecked_intent(legacy):
    from pathlib import Path

    from cervical_imu_lab.ui.session_bindings import preflight_workspace

    window, _ = legacy
    state = window.imu_comparison_tab.capture_methods_state()
    payload = {"settings_only": True, "settings": {"_domain": {"methods_study": state}}}
    preflight_workspace(payload, Path("unused"))
    state["displayed_result_id"] = "old-executed-study"
    with pytest.raises(ValueError, match="cannot carry evidence"):
        preflight_workspace(payload, Path("unused"))
