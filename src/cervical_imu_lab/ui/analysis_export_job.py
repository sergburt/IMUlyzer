"""Export frozen Analysis figures and assemble manuscript artwork from the selected saved result."""

import json
from contextlib import nullcontext
from dataclasses import replace

from cervical_imu_lab.services.analysis_catalogue import FIGURE_HOMES
from cervical_imu_lab.services.analysis_figure_labels import export_figure_folder, supplementary_export_folder
from cervical_imu_lab.services.analysis_grid_blocks import GRID_BLOCKS
from cervical_imu_lab.services.article_export import prepare_article_export
from cervical_imu_lab.services.figure_view import capture_view
from cervical_imu_lab.services.generated_figure_artifact import export_generated, prepare_artifact
from cervical_imu_lab.services.paired_boxplot_rendering import set_connections
from cervical_imu_lab.services.preview_snapshot import checkpoint, source_stamp
from cervical_imu_lab.services.scientific_identity import _canonical_sha256

from .analysis_preview_job import _render_lock


def export_analysis_figures(
    service, result, records, directory, cancel, cache, progress, artifacts, connections, skipped,
    supplementary=(), *, manuscript=False, video_bindings=None, historical_source=None,
):
    """Detached canvases only; unchanged snapshots reuse the verification cache."""
    ready = []
    try:
        cached = all((spec.sha256, connections) in artifacts for _, _, _, spec in records)
        # Artwork has already captured exact sources/settings. Byte-copy export
        # must not materialize the scientific source, even after a cold reopen.
        context = nullcontext(None) if cached else cache.source(result, records[0][0].source_sha256, cancel)
        with context as snapshot:
            for index, (analysis, figure_id, figure, spec) in enumerate(records):
                checkpoint()
                progress.put((index, len(records), f"{figure_id} · export files"))
                key = (spec.sha256, connections)
                if key not in artifacts:
                    with _render_lock:
                        set_connections(figure, connections)
                        export_spec = replace(spec, view_state=capture_view(figure))
                        data = service.figure_data(snapshot, figure_id, filters=spec.filters)
                        if _canonical_sha256(data) != spec.figure_data_sha256:
                            raise ValueError("Generated figure data no longer matches its specification")
                        artifacts[key] = prepare_artifact(
                            figure_id,
                            figure,
                            {**export_spec.canonical_payload(), "specification_sha256": export_spec.sha256},
                            data,
                            None,
                            {
                                "analysis_specification": analysis.canonical_payload(),
                                "paired_connections": connections,
                            },
                            cancel,
                        )
                ready.append(artifacts[key])
                progress.put((index + 1, len(records), figure_id))
            if not cached:
                entry = cache.sources[(id(result), records[0][0].source_sha256)]
                if source_stamp(result) != entry[1]:
                    raise ValueError("Analysis source changed during export; generate its new revision first")
            checkpoint()
            # Bound the binary cache just as the prepared canvas cache is bounded.
            while len(artifacts) > 52:
                del artifacts[next(iter(artifacts))]
            groups = {
                "explore": "Trajectories",
                "distributions": "Distributions",
                "repeatability": "Repeatability",
                "geometry": "Geometry",
            }
            folders = []
            for analysis, figure_id, _, _ in records:
                group = ("Supplementary" if figure_id in GRID_BLOCKS else
                         next(groups[h] for h, figures in FIGURE_HOMES.items() if figure_id in figures))
                label = export_figure_folder(
                    figure_id, service.definition(figure_id).title, analysis.figure_style,
                )
                folders.append(f"{group}/{label}")
            ready.extend(supplementary)
            folders.extend(f"Supplementary/{supplementary_export_folder(a)}" for a in supplementary)
            styles = {fid: analysis.figure_style for analysis, fid, _, _ in records}
            styles.update({
                a.figure_id: json.loads(dict(a.files)["specification.json"]).get("figure_style", "")
                for a in supplementary
            })
            if manuscript:
                from cervical_imu_lab.services.manuscript.export import prepare_manuscript_export

                if result is None and historical_source:
                    catalogue, run_id = historical_source
                    result = catalogue.resolve(run_id)
                with _render_lock:
                    article = prepare_manuscript_export(ready, styles, cancel, progress, result,
                                                        bindings=video_bindings)
            else:
                article = prepare_article_export(ready, styles, cancel, progress)
            return export_generated(
                ready,
                directory,
                cancel,
                progress,
                skipped=skipped,
                folder_names=folders,
                export_label="Analysis export",
                groups=(*groups.values(), "Supplementary", "Article"),
                article=article,
            )
    finally:
        for _, _, figure, _ in records:
            if figure is not None:
                figure.clear()
