"""Fail-closed trial/source validation without constructing a Qt application."""

from types import SimpleNamespace

import pytest

from cervical_imu_lab.ui.imu_comparison_workspace import ImuComparisonWorkspace


def _draft(source_snapshot):
    return SimpleNamespace(
        _selected_trial_ids=lambda: ("trial-a", "trial-b"),
        _trial_by_id={"trial-a": object(), "trial-b": object()},
        _uses_reviewed_static=lambda _family=None: False,
        _session_evidence_snapshot=None,
        _trial_source_snapshot=source_snapshot,
        adapter=SimpleNamespace(
            comparison_source_digests=lambda _: {
                "trial:trial-a": "a" * 64,
                "trial:trial-b": "b" * 64,
            }
        ),
    )


@pytest.mark.parametrize(
    "sources",
    [
        {"trial-a": "a" * 64, "trial-b": ""},
        {"trial-a": "a" * 64},
        {},
    ],
)
def test_missing_frozen_source_cannot_silently_adopt_current_source(sources):
    with pytest.raises(ValueError):
        ImuComparisonWorkspace._validate_current_bindings(_draft(sources))


def test_changed_frozen_source_is_rejected():
    with pytest.raises(ValueError, match="source"):
        ImuComparisonWorkspace._validate_current_bindings(_draft({"trial-a": "c" * 64, "trial-b": "b" * 64}))


def test_exact_complete_source_snapshot_is_allowed():
    ImuComparisonWorkspace._validate_current_bindings(_draft({"trial-a": "a" * 64, "trial-b": "b" * 64}))
