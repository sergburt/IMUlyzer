"""Finite, explicit acceptance limits; not corrections to measured signals."""

import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class CalibrationThresholds:
    minimum_acc_norm_g: float = 0.75
    maximum_acc_norm_g: float = 1.25
    maximum_corrected_gyro_rms_deg_s: float = 5.0

    def __post_init__(self):
        values = asdict(self)
        if any(isinstance(value, bool) or not math.isfinite(value) for value in values.values()):
            raise ValueError("Calibration limits must be finite numbers")
        if not 0 < self.minimum_acc_norm_g < self.maximum_acc_norm_g:
            raise ValueError("Minimum gravity must be positive and below maximum gravity")
        if self.maximum_corrected_gyro_rms_deg_s <= 0:
            raise ValueError("Maximum corrected angular-rate RMS must be positive")
        for name, value in values.items():
            object.__setattr__(self, name, float(value))

    def to_dict(self):
        return asdict(self)
