"""Standalone Stage E validation-status panel and export payload helpers.

The panel has no dependency on the main video workbench.  It reports what
evidence actually exists, emits JSON-ready schedule/manifest payloads, and
keeps investigator annotations, held-out status, and go/no-go evaluation
explicitly incomplete until supplied by the operator workflow.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from cervical_imu_lab.video.validation_evidence import (
    DEFAULT_STRATUM_COUNTS,
    AnnotationReview,
    AnnotationSchedule,
    EvidenceUse,
    GoNoGoCriteria,
    GoNoGoReport,
    MethodSelectionPlan,
    ValidationStratum,
)

_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_REQUIRED_SERIES = ("E1", "E2", "E3")


def _canonical_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class MovSourceReadiness:
    """Immutable source identity and readiness for one recorded-video series."""

    series_id: str
    source_video_name: str
    source_video_sha256: str
    trial_ids: tuple[str, ...]
    source_registered: bool
    presentation_timestamps_indexed: bool
    candidate_screening_complete: bool = False

    def __post_init__(self) -> None:
        series = self.series_id.strip().upper()
        name = self.source_video_name.strip()
        digest = self.source_video_sha256.strip().lower()
        trials = tuple(str(trial).strip() for trial in self.trial_ids)
        if series not in _REQUIRED_SERIES:
            raise ValueError("Stage E source series must be E1, E2, or E3")
        if not name.lower().endswith(".mov"):
            raise ValueError("Stage E validation source must be an original .MOV")
        if not _SHA256_PATTERN.fullmatch(digest):
            raise ValueError("Stage E source requires an immutable SHA-256 identity")
        if not trials or any(not trial for trial in trials) or len(trials) != len(set(trials)):
            raise ValueError("source readiness requires unique non-empty trial identifiers")
        if self.presentation_timestamps_indexed and not self.source_registered:
            raise ValueError("presentation timestamps cannot be ready before source registration")
        if self.candidate_screening_complete and not self.presentation_timestamps_indexed:
            raise ValueError("candidate screening requires indexed presentation timestamps")
        object.__setattr__(self, "series_id", series)
        object.__setattr__(self, "source_video_name", name)
        object.__setattr__(self, "source_video_sha256", digest)
        object.__setattr__(self, "trial_ids", trials)

    @property
    def ready_for_candidate_screening(self) -> bool:
        return self.source_registered and self.presentation_timestamps_indexed


@dataclass(frozen=True, slots=True)
class StageEPanelState:
    """Evidence state shown by :class:`StageEValidationPanel`."""

    sources: tuple[MovSourceReadiness, ...]
    schedule: AnnotationSchedule | None = None
    manual_reviews: tuple[AnnotationReview, ...] = ()
    held_out_audit: Mapping[str, Any] | None = None
    go_no_go_criteria: GoNoGoCriteria | None = None
    selection_plan: MethodSelectionPlan | None = None
    go_no_go_report: GoNoGoReport | None = None
    expected_reviewer_count: int = 2
    notes: str = ""

    def __post_init__(self) -> None:
        sources = tuple(self.sources)
        reviews = tuple(self.manual_reviews)
        if tuple(sorted(source.series_id for source in sources)) != _REQUIRED_SERIES:
            raise ValueError("Stage E panel requires exactly one E1, E2, and E3 source")
        if self.expected_reviewer_count < 1:
            raise ValueError("expected reviewer count must be positive")
        if self.schedule is not None:
            scheduled_series = {row.frame_key.series_id for row in self.schedule.entries}
            if scheduled_series != set(_REQUIRED_SERIES):
                raise ValueError("prespecified schedule must include E1, E2, and E3")
            source_identity = {
                source.series_id: (source.source_video_name, source.source_video_sha256)
                for source in sources
            }
            for row in self.schedule.entries:
                if source_identity[row.frame_key.series_id] != (
                    row.source_video_name,
                    row.frame_key.source_video_sha256,
                ):
                    raise ValueError("schedule source identity does not match panel source identity")
        if self.selection_plan is not None and self.go_no_go_criteria is None:
            raise ValueError("selection plan requires its pre-registered go/no-go criteria")
        if self.selection_plan is not None and (
            self.selection_plan.criteria_sha256 != self.go_no_go_criteria.criteria_sha256
        ):
            raise ValueError("selection plan is not bound to the panel go/no-go criteria")
        if self.go_no_go_report is not None and (
            self.selection_plan is None or self.go_no_go_criteria is None
        ):
            raise ValueError("go/no-go result requires criteria and a method-selection plan")
        if self.go_no_go_report is not None and (
            self.go_no_go_report.criteria_sha256 != self.go_no_go_criteria.criteria_sha256
        ):
            raise ValueError("go/no-go result is not bound to the panel criteria")
        object.__setattr__(self, "sources", sources)
        object.__setattr__(self, "manual_reviews", reviews)
        if self.held_out_audit is not None:
            object.__setattr__(self, "held_out_audit", MappingProxyType(dict(self.held_out_audit)))

    @property
    def reviewer_ids(self) -> tuple[str, ...]:
        return tuple(sorted({review.reviewer_id for review in self.manual_reviews}))

    @property
    def all_mov_sources_ready(self) -> bool:
        return all(source.ready_for_candidate_screening for source in self.sources)

    @property
    def schedule_status(self) -> str:
        if self.schedule is not None:
            return "PRESPECIFIED"
        if all(source.candidate_screening_complete for source in self.sources):
            return "SCREENING COMPLETE; SCHEDULE NOT PRESPECIFIED"
        if self.all_mov_sources_ready:
            return "TEMPLATE READY; FRAME SCREENING NOT COMPLETE"
        return "SOURCE REGISTRATION OR PTS INDEX INCOMPLETE"


def _scientific_scope_payload() -> dict[str, Any]:
    return {
        "processing_mode": "offline_recorded_video_primary",
        "evaluation_role": "held_out_manual_video_disagreement",
        "manual_video_reference_is_independent_metrological_ground_truth": False,
        "accuracy_claim_permitted": False,
        "imu_agreement_may_select_video_method": False,
        "missing_outputs_remain_missing": True,
        "frame_level_rows_are_not_independent_participants": True,
        "predictive_backend_nature_may_be_retained": True,
    }


def build_schedule_template_payload(state: StageEPanelState) -> dict[str, Any]:
    """Return an immutable-source schedule template without fake annotations."""

    source_rows = [
        {
            "series_id": source.series_id,
            "source_video_name": source.source_video_name,
            "source_video_sha256": source.source_video_sha256,
            "trial_ids": list(source.trial_ids),
            "source_registered": source.source_registered,
            "presentation_timestamps_indexed": source.presentation_timestamps_indexed,
            "candidate_screening_complete": source.candidate_screening_complete,
        }
        for source in sorted(state.sources, key=lambda item: item.series_id)
    ]
    slots: list[dict[str, Any]] = []
    if state.schedule is None:
        source_lookup = {source.series_id: source for source in state.sources}
        for series_id in _REQUIRED_SERIES:
            source = source_lookup[series_id]
            for trial_id in source.trial_ids:
                for stratum in ValidationStratum:
                    for slot_index in range(DEFAULT_STRATUM_COUNTS[stratum]):
                        slots.append(
                            {
                                "series_id": series_id,
                                "trial_id": trial_id,
                                "source_video_name": source.source_video_name,
                                "source_video_sha256": source.source_video_sha256,
                                "stratum": stratum.value,
                                "stratum_slot_index": slot_index,
                                "frame_index": None,
                                "pts": None,
                                "presentation_time_s": None,
                                "evidence_use": EvidenceUse.HELD_OUT_VALIDATION.value,
                                "annotation_status": "not_collected",
                                "holder_annotations": None,
                            }
                        )
        template_kind = "candidate_screening_and_frame_assignment"
        schedule_sha256 = None
    else:
        for row in state.schedule.entries:
            slots.append(
                {
                    "series_id": row.frame_key.series_id,
                    "trial_id": row.frame_key.trial_id,
                    "source_video_name": row.source_video_name,
                    "source_video_sha256": row.frame_key.source_video_sha256,
                    "stratum": row.stratum.value,
                    "stratum_slot_index": None,
                    "frame_index": row.frame_key.frame_index,
                    "pts": row.pts,
                    "presentation_time_s": row.presentation_time_s,
                    "evidence_use": row.evidence_use.value,
                    "annotation_status": "not_collected",
                    "holder_annotations": None,
                }
            )
        template_kind = "prespecified_frame_annotation"
        schedule_sha256 = state.schedule.schedule_sha256
    payload: dict[str, Any] = {
        "schema_version": "stage-e-schedule-template-v1",
        "template_kind": template_kind,
        "scientific_scope": _scientific_scope_payload(),
        "sources": source_rows,
        "per_trial_required_frame_count": int(sum(DEFAULT_STRATUM_COUNTS.values())),
        "required_stratum_counts": {
            stratum.value: DEFAULT_STRATUM_COUNTS[stratum] for stratum in ValidationStratum
        },
        "prespecified_schedule_sha256": schedule_sha256,
        "template_contains_manual_annotations": False,
        "slots": slots,
    }
    payload["template_sha256"] = _canonical_sha256(payload)
    return payload


def build_validation_manifest_payload(state: StageEPanelState) -> dict[str, Any]:
    """Describe current Stage E evidence without implying missing work exists."""

    source_status = {
        source.series_id: {
            "source_video_name": source.source_video_name,
            "source_video_sha256": source.source_video_sha256,
            "source_registered": source.source_registered,
            "presentation_timestamps_indexed": source.presentation_timestamps_indexed,
            "candidate_screening_complete": source.candidate_screening_complete,
            "trial_count": len(source.trial_ids),
        }
        for source in sorted(state.sources, key=lambda item: item.series_id)
    }
    review_counter = Counter(review.visibility.value for review in state.manual_reviews)
    held_out = dict(state.held_out_audit or {})
    payload: dict[str, Any] = {
        "schema_version": "stage-e-validation-manifest-v1",
        "scientific_scope": _scientific_scope_payload(),
        "source_status": source_status,
        "schedule": {
            "status": state.schedule_status,
            "prespecified": state.schedule is not None,
            "schedule_sha256": state.schedule.schedule_sha256 if state.schedule else None,
            "scheduled_frame_count": len(state.schedule.entries) if state.schedule else 0,
        },
        "manual_review": {
            "status": "COLLECTED" if state.manual_reviews else "NOT COLLECTED",
            "review_count": len(state.manual_reviews),
            "reviewer_count": len(state.reviewer_ids),
            "expected_reviewer_count": state.expected_reviewer_count,
            "expected_reviewer_count_met": len(state.reviewer_ids) >= state.expected_reviewer_count,
            "visibility_counts": dict(sorted(review_counter.items())),
            "manual_points_are_ground_truth": False,
        },
        "held_out_partition": {
            "status": "VERIFIED" if held_out.get("held_out_isolated") is True else "NOT VERIFIED",
            "audit": held_out or None,
        },
        "go_no_go": {
            "criteria_status": (
                "LOCKED BEFORE TUNING" if state.go_no_go_criteria is not None else "NOT REGISTERED"
            ),
            "criteria_sha256": (
                state.go_no_go_criteria.criteria_sha256 if state.go_no_go_criteria else None
            ),
            "selection_plan_status": (
                "REGISTERED" if state.selection_plan is not None else "NOT REGISTERED"
            ),
            "imu_agreement_used_for_method_selection": False,
            "evaluation_status": (
                "PASS"
                if state.go_no_go_report is not None and state.go_no_go_report.passed
                else "NO-GO"
                if state.go_no_go_report is not None
                else "NOT EVALUATED"
            ),
        },
        "notes": state.notes,
    }
    payload["manifest_sha256"] = _canonical_sha256(payload)
    return payload


def export_json_payload(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Write one deterministic UTF-8 JSON artifact and return its resolved path."""

    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(dict(payload), indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return target


class StageEValidationPanel(QWidget):
    """Read-only Stage E status plus integration-neutral export signals."""

    scheduleTemplateRequested = Signal(object)
    validationManifestRequested = Signal(object)

    def __init__(self, state: StageEPanelState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._state = state
        self.setObjectName("stageEValidationPanel")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        title = QLabel("Stage E · Video validation evidence")
        title.setObjectName("stageEValidationTitle")
        title.setStyleSheet("font-size: 17px; font-weight: 700;")
        layout.addWidget(title)

        scope_group = QGroupBox("Scientific scope")
        scope_layout = QVBoxLayout(scope_group)
        scope = QLabel(
            "Offline recorded-video validation · held-out manual image disagreement · "
            "not accuracy or ground truth · IMU agreement cannot select the video method."
        )
        scope.setWordWrap(True)
        scope.setObjectName("stageEScientificScope")
        scope_layout.addWidget(scope)
        layout.addWidget(scope_group)

        sources_group = QGroupBox("Immutable E1/E2/E3 MOV evidence")
        sources_layout = QVBoxLayout(sources_group)
        self.sources_table = QTableWidget(3, 6)
        self.sources_table.setObjectName("stageESourceTable")
        self.sources_table.setHorizontalHeaderLabels(
            ("Series", "Original MOV", "SHA-256", "PTS", "Screening", "Schedule")
        )
        self.sources_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.sources_table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.sources_table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.sources_table.verticalHeader().setVisible(False)
        self.sources_table.horizontalHeader().setStretchLastSection(True)
        sources_layout.addWidget(self.sources_table)
        layout.addWidget(sources_group)

        status_group = QGroupBox("Validation readiness")
        status_layout = QVBoxLayout(status_group)
        self.schedule_status_label = QLabel()
        self.schedule_status_label.setObjectName("stageEScheduleStatus")
        self.reviewer_status_label = QLabel()
        self.reviewer_status_label.setObjectName("stageEReviewerStatus")
        self.held_out_status_label = QLabel()
        self.held_out_status_label.setObjectName("stageEHeldOutStatus")
        self.go_no_go_status_label = QLabel()
        self.go_no_go_status_label.setObjectName("stageEGoNoGoStatus")
        for label in (
            self.schedule_status_label,
            self.reviewer_status_label,
            self.held_out_status_label,
            self.go_no_go_status_label,
        ):
            label.setWordWrap(True)
            status_layout.addWidget(label)
        layout.addWidget(status_group)

        button_row = QHBoxLayout()
        self.schedule_template_button = QPushButton("Create schedule template")
        self.schedule_template_button.setObjectName("stageEScheduleTemplateButton")
        self.manifest_button = QPushButton("Create validation manifest")
        self.manifest_button.setObjectName("stageEManifestButton")
        button_row.addWidget(self.schedule_template_button)
        button_row.addWidget(self.manifest_button)
        button_row.addStretch(1)
        layout.addLayout(button_row)
        layout.addStretch(1)

        self.schedule_template_button.clicked.connect(self._emit_schedule_template)
        self.manifest_button.clicked.connect(self._emit_manifest)
        self._refresh()

    @property
    def state(self) -> StageEPanelState:
        return self._state

    def set_state(self, state: StageEPanelState) -> None:
        self._state = state
        self._refresh()

    def schedule_template_payload(self) -> dict[str, Any]:
        return build_schedule_template_payload(self._state)

    def validation_manifest_payload(self) -> dict[str, Any]:
        return build_validation_manifest_payload(self._state)

    def _emit_schedule_template(self) -> None:
        self.scheduleTemplateRequested.emit(self.schedule_template_payload())

    def _emit_manifest(self) -> None:
        self.validationManifestRequested.emit(self.validation_manifest_payload())

    def _refresh(self) -> None:
        source_lookup = {source.series_id: source for source in self._state.sources}
        scheduled_counts = Counter(
            row.frame_key.series_id for row in self._state.schedule.entries
        ) if self._state.schedule else Counter()
        for row_index, series_id in enumerate(_REQUIRED_SERIES):
            source = source_lookup[series_id]
            values = (
                series_id,
                (
                    f"{source.source_video_name} · "
                    f"{'registered' if source.source_registered else 'not registered'}"
                ),
                source.source_video_sha256[:12] + "…",
                "indexed" if source.presentation_timestamps_indexed else "not indexed",
                "complete" if source.candidate_screening_complete else "not complete",
                (
                    f"{scheduled_counts[series_id]} frames"
                    if scheduled_counts[series_id]
                    else "not prespecified"
                ),
            )
            for column_index, value in enumerate(values):
                self.sources_table.setItem(row_index, column_index, QTableWidgetItem(value))
        self.sources_table.resizeColumnsToContents()

        self.schedule_status_label.setText(f"Schedule: {self._state.schedule_status}")
        if self._state.manual_reviews:
            reviewer_status = (
                f"{len(self._state.manual_reviews)} reviews from {len(self._state.reviewer_ids)} "
                f"reviewer(s); target={self._state.expected_reviewer_count}."
            )
        else:
            reviewer_status = "NOT COLLECTED — no manual annotations are claimed."
        self.reviewer_status_label.setText(f"Reviewer evidence: {reviewer_status}")

        held_out_verified = bool(
            self._state.held_out_audit
            and self._state.held_out_audit.get("held_out_isolated") is True
        )
        self.held_out_status_label.setText(
            "Held-out partition: VERIFIED"
            if held_out_verified
            else "Held-out partition: NOT VERIFIED"
        )
        if self._state.go_no_go_report is not None:
            go_no_go = "PASS" if self._state.go_no_go_report.passed else "NO-GO"
        elif self._state.go_no_go_criteria is not None:
            go_no_go = "CRITERIA LOCKED; NOT EVALUATED"
        else:
            go_no_go = "CRITERIA NOT REGISTERED; NOT EVALUATED"
        self.go_no_go_status_label.setText(f"Go/no-go: {go_no_go}")
        self.schedule_template_button.setEnabled(self._state.all_mov_sources_ready)
        self.manifest_button.setEnabled(True)


__all__ = [
    "MovSourceReadiness",
    "StageEPanelState",
    "StageEValidationPanel",
    "build_schedule_template_payload",
    "build_validation_manifest_payload",
    "export_json_payload",
]
