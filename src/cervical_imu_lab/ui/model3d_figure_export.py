"""Frozen figure preview/export using exactly the 3D workspace display reductions."""

import csv
from copy import deepcopy
from pathlib import Path
from uuid import uuid4

from PySide6.QtWidgets import QFileDialog, QLabel, QMessageBox, QPushButton, QVBoxLayout, QWidget

from cervical_imu_lab.persistence.atomic_json import atomic_json
from cervical_imu_lab.services.model3d_figures import FIGURES, report_from_source
from cervical_imu_lab.video.model3d.persistence import write_model_overlap_csv_bundle

from .model3d_overlap_panel import Model3DOverlapPanel


class Model3DFigureExportPanel(QWidget):
    def __init__(self, source, parent=None):
        super().__init__(parent)
        report = report_from_source(source)
        self.source = deepcopy(source)
        self.figure_id = "3D-TIMELINE"
        layout = QVBoxLayout(self)
        self.warning = QLabel(
            f"Frozen 3D sidecar {source['sidecar_sha256'][:12]} · "
            f"tracking revision {source['tracking_revision_id'] or 'legacy unrecorded'}\n"
            + "\n".join(source["limitations"])
        )
        self.warning.setWordWrap(True)
        layout.addWidget(self.warning)
        self.preview = Model3DOverlapPanel()
        self.preview.set_report(report)
        self.preview.tabs.currentChanged.connect(self._figure_changed)
        layout.addWidget(self.preview, 1)
        self.export_button = QPushButton("Export frozen figure, events and provenance…")
        self.export_button.clicked.connect(self.save)
        layout.addWidget(self.export_button)

    def _figure_changed(self, index):
        self.figure_id = tuple(FIGURES)[index]

    def set_figure(self, figure_id):
        if figure_id not in FIGURES:
            raise ValueError("Unknown 3D diagnostic figure")
        self.figure_id = figure_id
        self.preview.tabs.setCurrentIndex(tuple(FIGURES).index(figure_id))

    def export_to_directory(self, directory):
        report = report_from_source(self.source)
        destination = Path(directory) / f"model3d-{self.source['source_sha256'][:12]}-{uuid4().hex[:8]}"
        destination.mkdir(parents=True, exist_ok=False)
        atomic_json(destination / "source.json", self.source)
        atomic_json(
            destination / "figure_specification.json",
            {
                "schema": "cervical_imu_lab.model3d_figure.v1",
                "figure_id": self.figure_id,
                "source_sha256": self.source["source_sha256"],
                "heatmap_metric": self.preview.metric_selector.currentData(),
                "interference_scale": self.preview._interference_scale,
                "limitations": self.source["limitations"],
                "clean_publication_allowed": False,
            },
        )
        paths = write_model_overlap_csv_bundle(report, destination)
        # Keep limitations attached even when a CSV is circulated without its
        # manifest; add provenance columns without changing any numeric values.
        for path in paths.values():
            annotated = path.with_suffix(".annotated.csv")
            with path.open(encoding="utf-8", newline="") as original:
                reader = csv.DictReader(original)
                extra = ("publication_source_sha256", "tracking_revision_id", "evidence_limitations")
                with annotated.open("w", encoding="utf-8", newline="") as output:
                    writer = csv.DictWriter(output, fieldnames=list(reader.fieldnames or ()) + list(extra))
                    writer.writeheader()
                    for row in reader:
                        writer.writerow(
                            {
                                **row,
                                "publication_source_sha256": self.source["source_sha256"],
                                "tracking_revision_id": self.source["tracking_revision_id"],
                                "evidence_limitations": " ".join(self.source["limitations"]),
                            }
                        )
            annotated.replace(path)
        if self.figure_id != "3D-EVENTS":
            # Rendering is shared with the analysis panel, not a second metric engine.
            if self.figure_id == "3D-HEATMAP":
                self.preview._draw_heatmap()
                figure = self.preview.heatmap_figure
            else:
                figure = self.preview.timeline_figure
            from cervical_imu_lab.services.figure_presentation import add_figure_metadata

            footer = add_figure_metadata(figure,
                0.01,
                0.005,
                "\n".join(self.source["limitations"]) + f"\nSource {self.source['source_sha256'][:12]}",
                fontsize=6,
                va="top",
            )
            try:
                for extension in ("png", "svg", "pdf"):
                    figure.savefig(
                        destination / f"{self.figure_id}.{extension}", dpi=200, bbox_inches="tight"
                    )
            finally:
                if footer is not None:
                    footer.remove()
        return destination

    def save(self):
        directory = QFileDialog.getExistingDirectory(self, "Export frozen 3D evidence")
        if directory:
            try:
                destination = self.export_to_directory(directory)
                QMessageBox.information(self, "3D evidence exported", str(destination))
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "Cannot export 3D evidence", str(exc))
