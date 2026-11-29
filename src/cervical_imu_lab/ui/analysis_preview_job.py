"""Headless preview preparation. Qt widgets are created only by the UI thread."""

from concurrent.futures import CancelledError, ThreadPoolExecutor
from threading import RLock
from time import perf_counter

from cervical_imu_lab.services.preview_snapshot import checkpoint, verified_preview_snapshot
from cervical_imu_lab.services.scientific_figures import (
    APPROVED_DESIGNATIONS,
    APPROVED_EVIDENCE_CLASSES,
    APPROVED_INDEPENDENCE_DECLARATIONS,
    APPROVED_VIDEO_ROLES,
    CLEAN_INFERENTIAL_UNIT,
    REQUIRED_CLEAN_LIMITATIONS,
)

EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="analysis-preview")
_render_lock = RLock()


def prepare_preview(service, result, analysis, figure_id, cancel, *, cache=None, existing_figure=None,
                    existing_specification=None, video_bindings=None, artifact_store=None, connections=True):
    context = (
        cache.source(result, analysis.source_sha256, cancel)
        if cache is not None
        else verified_preview_snapshot(result, cancel)
    )
    with context as snapshot:
        return _prepare_snapshot(
            service, snapshot, analysis, figure_id, cancel, cache=cache, existing_figure=existing_figure,
            existing_specification=existing_specification, video_bindings=video_bindings,
            artifact_store=artifact_store, connections=connections
        )


def _prepare_snapshot(service, snapshot, analysis, figure_id, cancel, *, cache=None, existing_figure=None,
                      existing_specification=None, video_bindings=None, artifact_store=None, connections=True,
                      force_artifacts=False):
    analysis.validate_source(snapshot)
    from cervical_imu_lab.services.analysis_figure_cache import renderer_identity

    if (existing_figure is not None and existing_specification is not None
            and getattr(existing_figure, "_analysis_renderer_identity", None) != renderer_identity()):
        if (existing_specification.figure_id != figure_id
                or existing_specification.result_sha256 != analysis.source_sha256
                or any(existing_specification.filters.get(key) != value
                       for key, value in analysis.to_filters().items())):
            raise ValueError("Cached figure does not match the exact Analysis selection")
        existing_figure = None
    if existing_figure is not None and existing_specification is not None:
        spec = existing_specification
        if (spec.figure_id != figure_id or spec.result_sha256 != analysis.source_sha256
                or any(spec.filters.get(key) != value for key, value in analysis.to_filters().items())):
            raise ValueError("Cached figure does not match the exact Analysis selection")
        checkpoint()
        if cache is not None:
            cache.timings.update(specification_and_data_s=0.0, renderer_s=0.0)
            cache.status = "Reusing generated figure"
        _store_artifact(service, snapshot, analysis, existing_figure, spec, cancel,
                        artifact_store, connections)
        return existing_figure, spec
    start = perf_counter()
    if cache is not None:
        cache.status = "Preparing figure data"
    filters = analysis.to_filters()
    from cervical_imu_lab.services.analysis_catalogue import PROFILE_FIGURES
    from cervical_imu_lab.services.paired_video_boxplots import (
        BOX_IDS,
        FILTER_KEY,
        build_video_payload,
    )

    if (figure_id in BOX_IDS and analysis.video_sources_sha256) or figure_id in PROFILE_FIGURES:
        import json
        from cervical_imu_lab.services.direction_sign import POLICY
        key = (POLICY, analysis.source_sha256, analysis.cohort_trial_ids,
               analysis.estimator_branch_ids, analysis.video_sources_sha256, figure_id in PROFILE_FIGURES)
        prepared = getattr(cache, 'paired_video', {}) if cache is not None else {}
        rich_key = (*key[:-1], True)
        if key not in prepared and not key[-1] and rich_key in prepared:
            rich = prepared[rich_key]
            prepared[key] = {
                **{k: v for k, v in rich.items() if k != "profiles_schema"},
                "branches": {branch: {k: v for k, v in values.items()
                                      if k not in {"profiles", "imu_endpoint", "imu_displacement"}}
                             for branch, values in rich["branches"].items()},
            }
        if key not in prepared:
            prepared[key] = build_video_payload(
                snapshot, analysis, video_bindings if analysis.video_sources_sha256 else {}, cancel,
                include_profiles=figure_id in PROFILE_FIGURES)
            if len(prepared) > 4:
                del prepared[next(iter(prepared))]
            if cache is not None:
                cache.paired_video = prepared
        filters[FILTER_KEY] = json.dumps(
            prepared[key], sort_keys=True, separators=(',', ':'), allow_nan=False)
    specification = service.build_specification(
        figure_id=figure_id,
        result=snapshot,
        capstone=None,
        video_role=APPROVED_VIDEO_ROLES[0],
        evidence_class=APPROVED_EVIDENCE_CLASSES[0],
        independence=APPROVED_INDEPENDENCE_DECLARATIONS[0],
        inferential_unit=CLEAN_INFERENTIAL_UNIT,
        designation=APPROVED_DESIGNATIONS[0],
        limitations=REQUIRED_CLEAN_LIMITATIONS,
        filters=filters,
    )
    checkpoint()
    if cache is not None:
        cache.timings["specification_and_data_s"] = perf_counter() - start
        cache.status = "Drawing figure"
    start = perf_counter()
    # Independent Agg figures only. No pyplot state and no Qt canvas here.
    from cervical_imu_lab.services.rendered_figure_cache import force_figure_rendering

    with _render_lock, force_figure_rendering(force_artifacts):
        figure = existing_figure if existing_figure is not None else service.render(snapshot, specification)
    from cervical_imu_lab.services.figure_view import capture_view
    figure._analysis_export_default_view = capture_view(figure)
    figure._analysis_renderer_identity = renderer_identity()
    if cancel.is_set():
        if existing_figure is None:
            figure.clear()
        checkpoint()
    if cache is not None:
        cache.timings["renderer_s"] = perf_counter() - start
        cache.status = "Preparing reusable figure files"
    _store_artifact(service, snapshot, analysis, figure, specification, cancel, artifact_store, connections,
                    force=force_artifacts)
    if cache is not None:
        cache.status = "Completed"
    return figure, specification


def _store_artifact(service, snapshot, analysis, figure, specification, cancel, store, connections,
                    *, force=False):
    if store is None or (not force and store.get(analysis, specification.figure_id, connections) is not None):
        return
    from copy import deepcopy
    from dataclasses import replace

    from matplotlib.backends.backend_agg import FigureCanvasAgg

    from cervical_imu_lab.services.figure_view import apply_view, capture_view
    from cervical_imu_lab.services.generated_figure_artifact import prepare_artifact
    from cervical_imu_lab.services.paired_boxplot_rendering import set_connections
    from cervical_imu_lab.services.scientific_identity import _canonical_sha256

    with _render_lock:
        frozen = deepcopy(figure)
        FigureCanvasAgg(frozen)
        default = getattr(frozen, "_analysis_export_default_view", None)
        if default:
            apply_view(frozen, default)
        set_connections(frozen, connections)
        exported = replace(specification, view_state=capture_view(frozen))
        data = service.figure_data(snapshot, specification.figure_id, filters=specification.filters)
        if _canonical_sha256(data) != specification.figure_data_sha256:
            raise ValueError("Prepared Analysis figure data changed before artifact creation")
        try:
            artifact = prepare_artifact(specification.figure_id, frozen,
                {**exported.canonical_payload(), "specification_sha256": exported.sha256},
                data, None, {"analysis_specification": analysis.canonical_payload(),
                             "paired_connections": bool(connections)}, cancel)
        finally:
            frozen.clear()
        store.remember(analysis, specification, artifact, connections)


def prepare_all_previews(service, result, requests, cancel, cache, progress, existing, video_bindings=None,
                         artifact_store=None, connections=True, force_artifacts=False):
    """One immutable source for a batch; completed figures never touch Qt here."""
    completed, unavailable = {}, {}
    started = perf_counter()
    try:
        with cache.source(result, requests[0][0].source_sha256, cancel) as snapshot:
            for index, (analysis, figure_id) in enumerate(requests, 1):
                checkpoint()
                progress.put((index - 1, len(requests), figure_id))
                key = (analysis.sha256, figure_id)
                try:
                    completed[key] = _prepare_snapshot(
                        service,
                        snapshot,
                        analysis,
                        figure_id,
                        cancel,
                        cache=cache,
                        existing_figure=existing[key][0] if key in existing else None,
                        existing_specification=existing[key][1] if key in existing else None,
                        video_bindings=video_bindings,
                        artifact_store=artifact_store, connections=connections,
                        force_artifacts=force_artifacts,
                    )
                except CancelledError:
                    raise
                except ValueError as exc:
                    unavailable[key] = str(exc)
                progress.put((index, len(requests), figure_id))
            # Catch an input writer during the batch; never accept stale output.
            from cervical_imu_lab.services.preview_snapshot import source_stamp

            entry = cache.sources[(id(result), requests[0][0].source_sha256)]
            if source_stamp(result) != entry[1]:
                raise ValueError("Analysis has a changed source; register a new result revision")
            checkpoint()
        return completed, unavailable, perf_counter() - started
    except BaseException:
        for key, (figure, _) in completed.items():
            if key not in existing or figure is not existing[key][0]:
                figure.clear()
        raise
