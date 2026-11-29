"""Display provenance without conflating prediction with missing endpoint evidence."""

from collections.abc import Iterable
from dataclasses import dataclass

MODEL_PREDICTION_SOURCES = frozenset(
    {
        "neural_model_visible_prediction",
        "tapnext_model_visible_prediction",
        "tapnext_base_model_visible_prediction",
        "bootstapnext_model_visible_prediction",
        "tapir_model_visible_prediction",
        "bootstapir_model_visible_prediction",
        "tapir_online_model_visible_prediction",
        "bootstapir_online_model_visible_prediction",
        "cotracker3_model_visible_prediction",
        "tapnext_corrected_bidirectional_agreement",
        "tapnext_corrected_forward_prediction",
    }
)
REVIEWED_SOURCES = frozenset(
    {
        "reviewed_keyframe",
        "investigator_reviewed_initial_keyframe",
        "investigator_reviewed_correction_keyframe",
        "investigator_reviewed_keyframe",
        "investigator_reviewed_initial_mapping",
    }
)
NEURAL_BACKENDS = frozenset(
    {
        "tapnext",
        "tapnext_base",
        "bootstapnext",
        "tapir",
        "bootstapir",
        "tapir_online",
        "bootstapir_online",
        "cotracker3",
        "neural",
    }
)
LOW_CONFIDENCE_THRESHOLD = 0.45


@dataclass(frozen=True)
class ObservationDisplay:
    model_prediction: bool
    partial: bool
    qualifier: str
    low_confidence: bool
    detail: str

    @property
    def warning(self) -> bool:
        return self.partial or self.low_confidence


def observation_display(source: str, observed: Iterable[bool], confidence: float = 1.0) -> ObservationDisplay:
    model = source in MODEL_PREDICTION_SOURCES
    reviewed = source in REVIEWED_SOURCES
    manual = source.startswith("investigator_manual")
    derived = source == "temporally_smoothed_derived"
    partial = not (model or reviewed or manual) and not all(observed)
    qualifier = (
        "model prediction"
        if model
        else "manual reviewed"
        if reviewed
        else "manual draft"
        if manual
        else "derived/smoothed"
        if derived
        else "partial/inferred"
        if partial
        else ""
    )
    low = confidence < LOW_CONFIDENCE_THRESHOLD
    detail = f"Coordinate source={source}. "
    if model:
        detail += (
            "Model prediction; both endpoints passed the model-visibility and result-validity gates. "
            "Not an independent image observation or manual review. "
        )
    elif reviewed:
        detail += "Manually reviewed keyframe; not a model accuracy guarantee. "
    elif manual:
        detail += "Manual edit; review is pending. "
    elif derived:
        detail += "Derived coordinates; raw endpoint evidence remains separate. "
    elif partial:
        detail += "Incomplete direct endpoint evidence; some coordinates are inferred. "
    if low:
        detail += "Low confidence (display threshold <0.45); this score is not calibrated accuracy."
    return ObservationDisplay(model, partial, qualifier, low, detail.strip())
