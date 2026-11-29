"""Current manuscript numbering. Frozen analysis component IDs remain independently exportable."""

import json
from hashlib import sha256
from io import BytesIO

import matplotlib
import numpy as np
from pypdf import PdfReader, PdfWriter

from ..article_export import ArticleExport, _check_cancel, _supplementary_copies
from ..generated_figure_artifact import json_bytes
from . import data
from .components import component_figure
from .endpoints import endpoint_figure
from .omission import omission_figure
from .pages import pages, pdf_bytes
from .parameter_results import parameter_panels
from .parameters import parameter_figure
from .profiles import phase_figures, posture_figure, source_figure
from .timing import timing_figure
from .workflow import workflow_page

REVISION = "A017"
FIGURES = {
    3: ("Eight-node postures at movement start and end", "comparison_chain_postures"),
    4: (
        "Displacement magnitude and paired vector disagreement through movement",
        "comparison_displacement_phase",
    ),
    5: ("Paired endpoint displacement disagreement", "comparison_chain_postures"),
    6: ("Signed anterior–posterior and cranial–caudal differences", "comparison_chain_postures"),
    7: ("Postures with fewer retained nodes", "geometry_retained_postures"),
    8: ("Spatial omission by retained-node count, layout and location", "geometry_retained_postures"),
    9: ("Sensitivity to video timing offsets", "comparison_chain_postures"),
    10: ("Sensitivity to processing parameters", "comparison_chain_postures"),
}
CAPTIONS = {
    2: (
        "Inertial recordings, lateral video and holder geometry are combined at movement start "
        "to establish the initial geometry. The reconstruction supports geometric omission and "
        "paired IMU–video displacement analyses."
    ),
    3: (
        "Individual recordings and median eight-node positions for IMU and video at movement start "
        "and end. Both systems share the video-derived initial geometry."
    ),
    4: (
        "Upper curves show median start-referenced displacement magnitude separately for IMU and "
        "video. Each heatmap cell shows the movement median of the paired displacement-vector "
        "distance at that sensor and phase."
    ),
    5: (
        "Each dot represents one movement. Upper panels show the absolute difference of displacement "
        "magnitudes at movement end. Lower panels show the distance between the paired displacement "
        "vectors. Black marks show the median and 25th–75th percentiles."
    ),
    6: (
        "Each coloured dot is one movement’s signed IMU minus video difference in start-to-end "
        "displacement. Black dots show means with pointwise 95% confidence intervals based on within-"
        "series variance and Satterthwaite degrees of freedom. S8 is the fixed origin."
    ),
    7: (
        "Start and end postures for selected retained-node layouts. Dashed and dotted lines show the "
        "eight-node reference at movement start and end, respectively. Photographs illustrate posture."
    ),
    8: (
        "Top panels summarize the median across layouts within each movement, with the interquartile "
        "range across movements. Middle panels show a point per layout and a diamond for the median. "
        "Their whiskers span the full range "
        "of those layout medians. Bottom panels show location-specific RMS omission for the fixed "
        "representative layout at each count. S8 is a retained endpoint."
    ),
    9: (
        "Saved video timing was shifted in 100 ms steps. Each curve is one movement’s RMS "
        "disagreement across S7–S1 and native time–sensor pairs valid at every offset. Both "
        "displacement vectors use their corresponding start. The band spans the 25th–75th "
        "percentiles."
    ),
    10: (
        "Within each movement, subtract the nominal P14 disagreement from the setting-specific "
        "disagreement. Upper panels summarize the whole-movement RMS across S7–S1. Lower panels show "
        "final S1 vector disagreement. The marks summarize movements by median and interquartile "
        "range."
    ),
}


def frozen_source(artifact):
    files = dict(artifact.files)
    hashes = dict(artifact.checksums)
    for name in ("data.json", "specification.json"):
        if sha256(files[name]).hexdigest() != hashes[name]:
            raise ValueError(f"{artifact.figure_id}: frozen {name} checksum mismatch")
    spec = json.loads(files["specification.json"])
    selection = json.loads(spec["filters"]["analysis_specification"])
    return json.loads(files["data.json"]), selection


def build(number, bundle, run, component, style, cancel):
    meta = data.metadata(bundle) if bundle is not None else []
    if number == 3:
        return [posture_figure(component, style)], None
    if number == 4:
        phase = np.linspace(0, 1, 401)
        matrices = data.heatmaps(bundle, phase)
        return phase_figures(matrices, component, style), dict(
            phase_percent=100 * phase,
            sensors=data.ORDER[::-1],
            median_vector_disagreement_mm=dict(zip(data.DIRECTIONS, matrices, strict=True)),
        )
    if number == 5:
        points = data.endpoint_rows(bundle)
        return [endpoint_figure(meta, points)], dict(movements=points)
    if number == 6:
        points, intervals = data.endpoint_intervals(data.endpoint_rows(bundle))
        return [component_figure(meta, points, intervals)], dict(movements=points, intervals=intervals)
    if number == 7:
        return [source_figure("geometry_retained_postures", component, style)], None
    if number == 8:
        scores = data.omission_scores(bundle, cancel)
        return [omission_figure(scores)], dict(
            movements=meta,
            local_sensor_order=list(data.ORDER[-2::-1]),
            summaries={
                d: {
                    count: dict(per_movement_median_mm=a, per_layout_median_mm=b, local_rms_mm=c)
                    for count, (a, b, c) in rows.items()
                }
                for d, rows in scores.items()
            },
        )
    if number == 9:
        panels = data.timing_panels(bundle, run, cancel)
        return [timing_figure(panels)], dict(panels=panels, quantiles=[0.25, 0.5, 0.75])
    settings, panels = parameter_panels(bundle, cancel)
    return [parameter_figure(settings, panels, {t.trial_id: t.bout for t in bundle.trials})], dict(
        settings=settings, panels=panels, quantiles=[0.25, 0.5, 0.75]
    )


def prepare_manuscript_export(artifacts, styles, cancel, progress, run, *, bindings=None):
    """Render from the selected frozen run and its generated analysis components."""
    from ..analysis_selection import result_semantic_sha256

    by_id = {a.figure_id: a for a in artifacts}
    prepared = {}
    bundles = {}
    files = []
    entries = []
    book = PdfWriter()
    identity = result_semantic_sha256(run) if run is not None else None
    _check_cancel(cancel)
    progress.put((0, 1 + len(FIGURES), "Article · Figure 2 · Analysis workflow"))
    diagram = dict(
        number=2,
        title="Analysis workflow",
        caption=CAPTIONS[2],
        artwork_revision=REVISION,
        source_type="author-supplied Draw.io diagram",
        components=[],
        file="Article/Figure_2.tiff",
    )
    try:
        outputs, size, svg = workflow_page()
        diagram.update(
            status="exported",
            source="Article/Figure_2.drawio.svg",
            source_sha256=sha256(svg).hexdigest(),
            size_px=list(size),
            dpi=300,
            mode="RGB",
            formats={ext: sha256(value).hexdigest() for ext, value in outputs.items()},
            sha256=sha256(outputs["tiff"]).hexdigest(),
        )
        files.append((diagram["source"], svg))
        files.extend((f"Article/Figure_2.{ext}", value) for ext, value in outputs.items())
        diagram_pdf = outputs["pdf"]
    except (ValueError, OSError) as exc:
        diagram.update(status="skipped", reason=str(exc))
        diagram_pdf = None
    entries.append(diagram)
    for number, (title, fid) in FIGURES.items():
        _check_cancel(cancel)
        progress.put((number - 2, 1 + len(FIGURES), f"Article · Figure {number} · {title}"))
        stem = f"Article/Figure_{number}"
        entry = dict(
            number=number,
            title=title,
            components=[fid],
            file=stem + ".tiff",
            caption=CAPTIONS[number],
            artwork_revision="A019" if number == 8 else REVISION,
        )
        try:
            if fid not in by_id:
                raise ValueError(f"Generate the {fid} source for this selection")
            if fid not in prepared:
                prepared[fid] = frozen_source(by_id[fid])
            component, selection = prepared[fid]
            if run is None or (selection["source_run_id"], selection["source_sha256"]) != (
                run.run_id,
                identity,
            ):
                raise ValueError("Generated component and selected run have different source identities")
            ids = tuple(selection["cohort_trial_ids"])
            if set(selection["visible_trial_ids"]) != set(ids):
                raise ValueError("Use the complete visible cohort for manuscript figures")
            style = styles.get(fid) or selection["figure_style"]
            from ..analysis_styles import figure_config

            if figure_config(json.loads(style), fid).get("article_width_mm") != 180:
                raise ValueError("Generate manuscript source artwork at 180 mm with Style 3")
            entry.update(
                run_id=run.run_id,
                run_sha256=identity,
                trial_ids=list(ids),
                source_data_sha256=dict(by_id[fid].checksums)["data.json"],
            )
            bundle = None
            if number not in (3, 7):
                key = (ids, selection.get("video_sources_sha256", ""))
                if key not in bundles:
                    bundle = data.paired_bundle(run, ids, cancel, bindings=bindings)
                    if key[1] and bundle.extras["binding_identity"] != key[1]:
                        raise ValueError("Paired video revisions differ from the generated selection")
                    bundles[key] = bundle
                bundle = bundles[key]
                entry["video_sources_sha256"] = bundle.extras["binding_identity"]
            with matplotlib.rc_context(matplotlib.rcParamsDefault):
                figures, measurements = build(number, bundle, run, component, style, cancel)
                try:
                    outputs, size = pages(number, figures)
                finally:
                    for figure in figures:
                        figure.clear()
            _check_cancel(cancel)
            book.add_page(PdfReader(BytesIO(outputs["pdf"])).pages[0])
            files.extend((stem + "." + ext, value) for ext, value in outputs.items())
            if measurements is not None:
                payload = json_bytes(measurements)
                entry.update(
                    measurements=stem + ".data.json", measurements_sha256=sha256(payload).hexdigest()
                )
                files.append((entry["measurements"], payload))
            entry.update(
                status="exported",
                sha256=sha256(outputs["tiff"]).hexdigest(),
                formats={ext: sha256(value).hexdigest() for ext, value in outputs.items()},
                size_px=list(size),
                dpi=300,
                mode="RGB",
            )
        except (ValueError, KeyError, FileNotFoundError) as exc:
            entry.update(status="skipped", reason=str(exc))
        entries.append(entry)
    supplementary, supp_entries = _supplementary_copies(by_id, styles, cancel, progress)
    files.extend(supplementary)
    if len(book.pages) == len(FIGURES):
        files.append(("Article/Figures_3-10.pdf", pdf_bytes(book)))
        if diagram_pdf is not None:
            book.insert_page(PdfReader(BytesIO(diagram_pdf)).pages[0], 0)
            files.append(("Article/Figures_2-10.pdf", pdf_bytes(book)))
    manifest = dict(
        schema="cervical_imu_lab.manuscript.v1",
        artwork_revision="A019",
        excluded=[1],
        numbering_source="A017 review-approved manuscript Figures 2–10",
        figures=entries,
        supplementary=supp_entries,
    )
    files.extend(
        [
            ("Article/manifest.json", json_bytes(manifest)),
            (
                "Article/README.txt",
                (
                    "Manuscript Figures 2–10. Print at 180 mm width.\n"
                    "Figure 1 is supplied separately. Figure 2 comes from the editable Draw.io SVG. "
                    "See manifest.json for figure captions, "
                    "run identities, missing inputs and file checksums.\n"
                ).encode(),
            ),
        ]
    )
    _check_cancel(cancel)
    return ArticleExport(tuple(files), tuple(entries), manifest["numbering_source"])
