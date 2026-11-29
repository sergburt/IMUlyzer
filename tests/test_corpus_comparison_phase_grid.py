from __future__ import annotations

import numpy as np

from cervical_imu_lab.estimation.corpus_comparison import (
    COMPARISON_PHASE_PERCENT,
    _phase_resample_boolean,
    _phase_resample_numeric,
)


def test_comparison_grid_is_fixed_101_points_and_never_bridges_missing_runs() -> None:
    source_phase = np.asarray([0.0, 20.0, 40.0, 60.0, 80.0, 100.0])
    values = np.asarray([0.0, 2.0, np.nan, np.nan, 8.0, 10.0])[:, None]
    valid = np.asarray([True, True, False, False, True, True])[:, None]

    resampled, resampled_valid = _phase_resample_numeric(
        values,
        valid,
        source_phase,
        COMPARISON_PHASE_PERCENT,
    )

    assert COMPARISON_PHASE_PERCENT.shape == (101,)
    assert np.array_equal(COMPARISON_PHASE_PERCENT, np.arange(101, dtype=np.float64))
    assert np.all(resampled_valid[:21, 0])
    assert not np.any(resampled_valid[21:80, 0])
    assert np.all(resampled_valid[80:, 0])
    assert np.isnan(resampled[21:80, 0]).all()
    assert resampled[10, 0] == 1.0
    assert resampled[90, 0] == 9.0


def test_boolean_diagnostics_are_resampled_only_inside_valid_runs() -> None:
    source_phase = np.asarray([0.0, 20.0, 40.0, 60.0, 80.0, 100.0])
    values = np.asarray([True, False, True, True, False, True])[:, None]
    valid = np.asarray([True, True, False, False, True, True])[:, None]

    resampled = _phase_resample_boolean(
        values,
        valid,
        source_phase,
        COMPARISON_PHASE_PERCENT,
    )

    assert not np.any(resampled[21:80, 0])
    assert resampled[0, 0]
    assert not resampled[20, 0]
    assert not resampled[80, 0]
    assert resampled[100, 0]
