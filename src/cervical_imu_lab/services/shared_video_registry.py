"""Append-only video evidence revisions, owned by RUNs rather than display tabs."""

import hashlib
import json
import logging
import marshal
from copy import deepcopy
from dataclasses import dataclass


@dataclass
class _PreparedRegistryRestore:
    """Owned, validated data for one worker-to-UI handoff, not a persisted proof."""

    state: dict
    content_guard: str
    consumed: bool = False


def _prepared_content_guard(state):
    # Registry restore accepts JSON-native state. Marshal v2 traverses it in C
    # without v3+'s reference-count/sharing flags, which can change solely when
    # the temporary validating owner is released between worker and UI threads.
    # Encoding only: never load marshal bytes, and never persist this guard.
    return hashlib.sha256(marshal.dumps(state, 2)).hexdigest()


def identity(payload):
    from cervical_imu_lab.persistence.canonical_json import canonical_json_sha256
    from cervical_imu_lab.services.session_verification import verified_digest

    # Canonical JSON sorts native dictionary keys. Normalise just this small
    # envelope for guard reuse across independently assembled figure sources;
    # leave custom mappings and every nested scientific value untouched.
    guarded = dict(sorted(payload.items())) if type(payload) is dict else payload
    return verified_digest(
        "cervical_imu_lab.shared_video_registry.identity.v1", guarded,
        lambda: canonical_json_sha256(guarded, ensure_ascii=True),
    )


class SharedVideoRegistry:
    schema = "cervical_imu_lab.shared_video_registry.v1"
    _RESTORE_FIELDS = (
        "datasets", "comparisons", "runs", "figures", "geometry_mappings",
        "current_datasets", "active_figure",
    )

    def __init__(self):
        self.datasets = {}
        self.comparisons = {}
        self.runs = {}
        self.figures = {}
        self.geometry_mappings = {}
        self.current_datasets = {}
        self.active_figure = None
        self.revision = 0
        self._listeners = []
        self._dataset_listeners = []
        self._comparison_listeners = []
        self._publication_evidence = {}

    def subscribe_comparisons(self, callback, *, replay=False):
        """Observe calculated snapshots; callbacks run on the caller's thread.

        Qt consumers must connect through a queued signal. No calculation or
        active RUN/trial binding is changed by this publication-only channel.
        """
        if callback not in self._comparison_listeners:
            self._comparison_listeners.append(callback)
        if replay:
            self.replay_comparisons(callback)

    def unsubscribe_comparisons(self, callback):
        if callback in self._comparison_listeners:
            self._comparison_listeners.remove(callback)

    @staticmethod
    def _publication_source(evidence):
        dataset, records, details = evidence
        payload = {
            "schema": "cervical_imu_lab.shared_video_figure.v1",
            "figure_index": 1,
            "dataset": deepcopy(dataset),
            "comparisons": deepcopy(records),
            "playhead_video_time_s": None,
            "visible_branch_ids": None,
            "comparison_identities": [item["comparison_sha256"] for item in records],
            "export_tier": "diagnostic_video_measurement_not_ground_truth",
            **deepcopy(details),
        }
        return {**payload, "specification_sha256": identity(payload)}

    @staticmethod
    def prepare_publication_source(evidence):
        """Pure-data copy/hash boundary suitable for a coordinated load worker."""
        return SharedVideoRegistry._publication_source(evidence)

    def _emit_comparison_evidence(self, evidence, callback=None, *, prepare_source=None):
        callbacks = (callback,) if callback is not None else tuple(self._comparison_listeners)
        for listener in callbacks:
            try:
                source = (self._publication_source(evidence) if prepare_source is None
                          else prepare_source(evidence))
                listener(source)
            except Exception:
                # A display subscriber must never turn a completed calculation
                # into a failure, or prevent another subscriber seeing it.
                logging.getLogger(__name__).exception("Shared comparison publication subscriber failed")

    def _retain_comparison_evidence(self, dataset, records, *, details=None, notify=True):
        records = sorted(records, key=lambda row: row["comparison_sha256"])
        if not records:
            return False
        details = {"source_kind": "processing", **(details or {})}
        key = identity({"dataset": dataset["dataset_sha256"],
                        "comparisons": [row["comparison_sha256"] for row in records], **details})
        if key in self._publication_evidence:
            return False
        # Internal references are already detached records; one dataset per
        # trial/group, never copied inside a Methods configuration loop.
        evidence = (dataset, records, details)
        self._publication_evidence[key] = evidence
        if notify:
            self._emit_comparison_evidence(evidence)
        return True

    def replay_comparisons(self, callback=None, *, prepare_source=None):
        """Replay cached successful evidence after restore; never call compare.

        An optional coordinator may prepare each detached source in a worker.
        Only the evidence tuple is passed to it; UI listeners are always invoked
        here on the calling thread, with an independently copied source each.
        """
        for record in self.comparisons.values():
            dataset = self.datasets.get(record.get("binding", {}).get("dataset_sha256"))
            if dataset is not None and record.get("available"):
                self._retain_comparison_evidence(dataset, [record], notify=False)
        for evidence in tuple(self._publication_evidence.values()):
            self._emit_comparison_evidence(evidence, callback, prepare_source=prepare_source)

    def register_methods_comparisons(self, result):
        """Publish stored native Methods comparisons without evaluating a method.

        Group configurations by exact trial/dataset to avoid copying the large
        unchanged video data once per grid cell. Frozen Methods snapshots, not
        the registry's current mutable binding, supply the historical dataset.
        """
        from cervical_imu_lab.estimation.comparison_runner import comparison_result_identity_sha256
        from cervical_imu_lab.services.comparison_registry import comparison_execution_sha256
        from cervical_imu_lab.video.measurement_dataset import json_safe, validate_dataset
        from cervical_imu_lab.video.shared_comparison import validate_comparison
        from cervical_imu_lab.video.trial_alignment import validate_alignment

        if str(result.state) != "complete":
            return 0
        snapshot = next((item for item in result.manifest.evidence_snapshots
                         if item.name == "methods:video_reference"), None)
        if snapshot is None:
            return 0
        payload = json.loads(snapshot.canonical_json)
        parent = result.manifest.parent_run
        if (payload.get("schema") != "methods_video_reference.v1" or parent is None
                or payload.get("parent_run") != parent.to_dict()):
            raise ValueError("Methods shared measurements do not bind their frozen parent RUN")
        groups, verified = {}, set()
        for attempt in result.records:
            if attempt.output is None or str(attempt.status) not in {"completed", "cached"}:
                continue
            record = attempt.output.metadata.get("shared_video_comparison")
            if record is None:
                continue
            record = json_safe(record)
            validate_comparison(record)
            if not record.get("available"):
                continue
            trial = attempt.attempt.trial_id
            row = payload.get("trials", {}).get(trial)
            if row is None:
                raise ValueError(f"{trial}: Methods shared comparison lacks its frozen video evidence")
            dataset = row.get("dataset") or payload.get("datasets", {}).get(row.get("dataset_sha256"))
            if dataset is None:
                raise ValueError(f"{trial}: frozen Methods video dataset is missing")
            dataset_id = dataset["dataset_sha256"]
            if dataset_id not in verified:
                validate_dataset(dataset)
                verified.add(dataset_id)
            validate_alignment(row["alignment"], trial_id=trial,
                               video_sha256=dataset["video_identity"]["sha256"])
            binding = record["binding"]
            if (binding.get("run_id") != parent.name or binding.get("run_sha256") != parent.sha256
                    or binding.get("trial_id") != trial or binding.get("dataset_sha256") != dataset_id
                    or binding.get("alignment_sha256") != row["alignment"]["alignment_sha256"]
                    or binding.get("configuration_sha256")
                    != attempt.attempt.configuration.configuration_sha256):
                raise ValueError(f"{trial}: Methods shared comparison provenance differs from its attempt")
            key = (trial, dataset_id)
            entry = groups.setdefault(key, (dataset, [], {}))
            entry[1].append(record)
            entry[2][record["comparison_sha256"]] = (
                f"{attempt.attempt.configuration.orientation.value} · "
                f"{binding['configuration_sha256'][:10]}"
            )
        published = 0
        if not groups:
            return published
        result_sha256 = comparison_result_identity_sha256(result)
        execution_sha256 = comparison_execution_sha256(result)
        for (trial, _), (dataset, records, labels) in groups.items():
            published += self._retain_comparison_evidence(dataset, records, details={
                "source_kind": "methods_native",
                "source_label": f"Methods · {result.manifest.run_id} · {trial}",
                "comparison_labels": labels,
                "methods_run_id": result.manifest.run_id,
                "methods_result_sha256": result_sha256,
                "methods_execution_sha256": execution_sha256,
                "methods_video_evidence_sha256": snapshot.sha256,
            })
        return published

    def subscribe_datasets(self, callback):
        """Observe completed evidence for independent, asynchronous library indexing."""
        if callback not in self._dataset_listeners:
            self._dataset_listeners.append(callback)

    def unsubscribe_datasets(self, callback):
        if callback in self._dataset_listeners:
            self._dataset_listeners.remove(callback)

    def subscribe(self, callback):
        if callback not in self._listeners:
            self._listeners.append(callback)

    def unsubscribe(self, callback):
        if callback in self._listeners:
            self._listeners.remove(callback)

    def _changed(self):
        self.revision += 1
        for callback in tuple(self._listeners):
            callback()

    def notify_changed(self):
        """Publish one completed batch of ``bind_registered(..., notify=False)`` edits."""
        self._changed()

    def register_dataset(self, dataset):
        """Validate a new completed dataset once and retain an owned detached copy."""
        from cervical_imu_lab.video.measurement_dataset import validate_dataset

        validate_dataset(dataset)
        dataset_id = dataset["dataset_sha256"]
        if dataset_id not in self.datasets:
            self._adopt_verified_dataset(deepcopy(dataset))
        return dataset_id

    def _adopt_verified_dataset(self, dataset):
        """Transfer an owned, worker-validated record without GUI-sized copies.

        Internal only: callers must validate off-thread before transferring ownership
        and must never mutate the retained value. Public inputs use register_dataset.
        """
        dataset_id = dataset["dataset_sha256"]
        if dataset_id not in self.datasets:
            self.datasets[dataset_id] = dataset
            for callback in tuple(self._dataset_listeners):
                callback(self.datasets[dataset_id])
        return dataset_id

    def register_geometry_mapping(self, snapshot):
        """Retain validated single-frame geometry separately from tracked motion."""
        from cervical_imu_lab.services.processing_geometry import (
            restore_geometry,
            validate_video_mapping,
        )

        validate_video_mapping(restore_geometry(snapshot))
        key = snapshot["snapshot_sha256"]
        if key not in self.geometry_mappings:
            # Keep the same JSON container types before and after save/reopen.
            # Tuple/list normalization does not change the content-addressed digest.
            self.geometry_mappings[key] = json.loads(json.dumps(snapshot, allow_nan=False))
            self._changed()
        return key

    def publish_dataset(self, dataset):
        """Select a completed preparation revision, independent of RUN historical bindings."""
        key = self.register_dataset(dataset)
        source = dataset["video_identity"]["sha256"]
        if self.current_datasets.get(source) != key:
            self.current_datasets[source] = key
            self._changed()
        return key

    def bind(self, run_id, trial_id, dataset, alignment):
        """Public untrusted-payload entry point; never skip dataset validation."""
        dataset_id = self.register_dataset(dataset)
        return self.bind_registered(run_id, trial_id, dataset_id, alignment)

    def bind_registered(self, run_id, trial_id, dataset_id, alignment, *, notify=True):
        """Bind a validated dataset; batch callers publish their changes once afterward."""
        from cervical_imu_lab.persistence.hashing import canonicalize
        from cervical_imu_lab.video.trial_alignment import validate_alignment

        if dataset_id not in self.datasets:
            raise ValueError("Register the exact video dataset before binding a trial")
        dataset = self.datasets[dataset_id]
        validate_alignment(alignment, trial_id=trial_id, video_sha256=dataset["video_identity"]["sha256"])
        binding = {"dataset_sha256": dataset_id, "alignment": canonicalize(alignment)}
        binding["binding_sha256"] = identity(binding)
        entry = self.runs.setdefault(str(run_id), {}).setdefault(str(trial_id),
                                                               {"revisions": [], "active": None})
        if entry["active"] == binding["binding_sha256"]:
            return False
        if not any(item["binding_sha256"] == binding["binding_sha256"] for item in entry["revisions"]):
            entry["revisions"].append(binding)
        entry["active"] = binding["binding_sha256"]
        if notify:
            self._changed()
        return True

    def _binding(self, run_id, trial_id):
        entry = self.runs.get(str(run_id), {}).get(str(trial_id))
        if not entry or not entry["active"]:
            raise ValueError("No shared tracked video measurement is bound to this RUN and trial.")
        return next(item for item in entry["revisions"] if item["binding_sha256"] == entry["active"])

    def resolve(self, run_id, trial_id):
        binding = self._binding(run_id, trial_id)
        return {"dataset": deepcopy(self.datasets[binding["dataset_sha256"]]),
                "alignment": deepcopy(binding["alignment"]), "binding_sha256": binding["binding_sha256"]}

    def reference_input(self, run_id, trial_id):
        """Capture an owned dataset reference for deferred worker preparation.

        Registry datasets are append-only owned records, never edited in place.
        Consumers must detach/validate in their worker before calculation. Only
        the small binding is copied here; public resolve retains its copy contract.
        """
        binding = self._binding(run_id, trial_id)
        return {"dataset": self.datasets[binding["dataset_sha256"]],
                "alignment": deepcopy(binding["alignment"]), "binding_sha256": binding["binding_sha256"]}

    def invalidate(self, run_id, trial_id):
        """Detach an incompatible active selection; retain every historical revision."""
        entry = self.runs.get(str(run_id), {}).get(str(trial_id))
        if entry and entry["active"]:
            entry["active"] = None
            self._changed()

    def compare(self, run, trial_id, *, branch_id=None, run_sha256=None, allow_calculation=True):
        from cervical_imu_lab.services.analysis_selection import result_semantic_sha256
        from cervical_imu_lab.video.shared_comparison import METRIC, SCHEMA, compare_trial

        binding = self._binding(run.run_id, trial_id)
        run_sha256 = run_sha256 or result_semantic_sha256(run)
        key = identity({"run": run_sha256, "run_id": run.run_id, "trial": trial_id,
                        "branch": branch_id, "binding": binding["binding_sha256"],
                        "metric_definition": METRIC, "comparison_schema": SCHEMA})
        # Callers supply a semantic RUN digest so changed inputs cannot hit an old cache.
        if key in self.comparisons:
            return deepcopy(self.comparisons[key])
        if not allow_calculation:
            raise ValueError(
                "No saved shared comparison exists for this exact selection; prepare a new preview.")
        source = self.resolve(run.run_id, trial_id)
        result = compare_trial(run, trial_id, source["dataset"], source["alignment"],
                               branch_id=branch_id, run_sha256=run_sha256)
        self.comparisons.setdefault(key, deepcopy(result))
        if result.get("available"):
            self._retain_comparison_evidence(self.datasets[binding["dataset_sha256"]],
                                             [self.comparisons[key]])
        return deepcopy(result)

    def to_dict(self):
        payload = {"schema": self.schema, "datasets": deepcopy(self.datasets),
                   "comparisons": deepcopy(self.comparisons), "runs": deepcopy(self.runs),
                   "figures": deepcopy(self.figures), "active_figure": self.active_figure}
        if self.geometry_mappings:
            payload["geometry_mappings"] = deepcopy(self.geometry_mappings)
        if self.current_datasets:
            payload["current_datasets"] = deepcopy(self.current_datasets)
        return {**payload, "sha256": identity(payload)}

    def restore(self, payload, *, notify=False):
        """Restore historical bytes without calculations or implicit view callbacks.

        Session restoration installs its dependent view state separately. A caller
        may explicitly request notifications after guarding its own refresh paths.
        """
        from cervical_imu_lab.video.measurement_dataset import validate_dataset
        from cervical_imu_lab.video.shared_comparison import validate_comparison
        from cervical_imu_lab.video.trial_alignment import validate_alignment

        source = deepcopy(payload)
        digest = source.pop("sha256", None)
        if source.get("schema") != self.schema or identity(source) != digest:
            raise ValueError("Shared video registry snapshot identity mismatch")
        mappings = SharedVideoRegistry()
        for key, snapshot in source.get("geometry_mappings", {}).items():
            if mappings.register_geometry_mapping(snapshot) != key:
                raise ValueError("Shared initial geometry identity mismatch")
        for key, dataset in source["datasets"].items():
            validate_dataset(dataset)
            if key != dataset["dataset_sha256"]:
                raise ValueError("Shared video dataset identity mismatch")
        for video, key in source.get("current_datasets", {}).items():
            if key not in source["datasets"] or source["datasets"][key]["video_identity"]["sha256"] != video:
                raise ValueError("Current Video preparation revision has a mismatched source identity")
        for trials in source["runs"].values():
            for trial_id, entry in trials.items():
                for binding in entry["revisions"]:
                    value = dict(binding)
                    signature = value.pop("binding_sha256")
                    if identity(value) != signature or value["dataset_sha256"] not in source["datasets"]:
                        raise ValueError("Shared video binding identity mismatch")
                    validate_alignment(value["alignment"], trial_id=trial_id,
                                       video_sha256=source["datasets"][value["dataset_sha256"]]
                                       ["video_identity"]["sha256"])
                if entry["active"] is not None and entry["active"] not in {
                        item["binding_sha256"] for item in entry["revisions"]}:
                    raise ValueError("Shared video active revision is missing")

        def validate_record_binding(record):
            validate_comparison(record)
            binding = record.get("binding", {})
            dataset_id = binding.get("dataset_sha256")
            if dataset_id not in source["datasets"]:
                raise ValueError("Historical comparison dataset is missing")
            entry = source["runs"].get(str(binding.get("run_id")), {}).get(str(binding.get("trial_id")))
            if entry is None:
                raise ValueError("Historical comparison has no parent RUN/trial binding")
            # Unavailable attempts may explicitly record a missing or mismatched
            # frozen RUN alignment. Do not turn those failures into valid results.
            if record.get("available") and not any(
                revision["dataset_sha256"] == dataset_id
                and revision["alignment"]["alignment_sha256"] == binding.get("alignment_sha256")
                for revision in entry["revisions"]
            ):
                raise ValueError("Historical comparison alignment is not a retained RUN revision")

        for key, record in source["comparisons"].items():
            validate_record_binding(record)
            if record.get("available"):
                binding = record["binding"]
                entry = source["runs"][str(binding["run_id"])][str(binding["trial_id"])]
                allowed_keys = set()
                for revision in entry["revisions"]:
                    if (revision["dataset_sha256"] != binding["dataset_sha256"]
                            or revision["alignment"]["alignment_sha256"] != binding["alignment_sha256"]):
                        continue
                    cache_binding = {"run": binding["run_sha256"], "run_id": binding["run_id"],
                                     "trial": binding["trial_id"], "branch": binding.get("branch_id"),
                                     "binding": revision["binding_sha256"]}
                    # Older saved caches did not include the metric. Retain those
                    # records read-only; current selection never uses their key.
                    allowed_keys.add(identity(cache_binding))
                    allowed_keys.add(identity({**cache_binding, "run": None}))
                    allowed_keys.add(identity({**cache_binding,
                        "metric_definition": record["metric_definition"],
                        "comparison_schema": record["schema"]}))
                if key not in allowed_keys:
                    raise ValueError("Historical comparison cache identity does not match its selection")
        for key, specification in source.get("figures", {}).items():
            value = dict(specification)
            signature = value.pop("specification_sha256", None)
            if (signature != key or identity(value) != signature
                    or value.get("schema") != "cervical_imu_lab.shared_video_figure.v1"):
                raise ValueError("Historical shared video figure identity mismatch")
            dataset = value.get("dataset")
            validate_dataset(dataset)
            dataset_id = dataset["dataset_sha256"]
            if dataset_id not in source["datasets"]:
                raise ValueError("Historical figure dataset is missing from the registry")
            records = value.get("comparisons", [])
            if value.get("comparison_identities") != [row.get("comparison_sha256") for row in records]:
                raise ValueError("Historical figure comparison identities do not match its records")
            for record in records:
                validate_record_binding(record)
                if record["binding"]["dataset_sha256"] != dataset_id:
                    raise ValueError("Historical figure mixes unrelated video datasets")
        active_figure = source.get("active_figure")
        if active_figure is not None and active_figure not in source.get("figures", {}):
            raise ValueError("Selected historical video figure is missing")
        self.datasets, self.comparisons, self.runs = source["datasets"], source["comparisons"], source["runs"]
        self.figures = source.get("figures", {})
        self.geometry_mappings = mappings.geometry_mappings
        self.current_datasets = source.get("current_datasets", {})
        self.active_figure = active_figure
        self._notify_restored(notify=notify)

    @classmethod
    def prepare_restore(cls, payload):
        """Verify/copy historical evidence once, without UI listeners or publication.

        The returned data belongs exclusively to this preparation until consumed.
        Its structural guard is not a scientific digest; all persisted scientific
        identities have already been checked by the normal restore path.
        """
        checked = cls()
        checked.restore(payload)
        state = {name: getattr(checked, name) for name in cls._RESTORE_FIELDS}
        return _PreparedRegistryRestore(state, _prepared_content_guard(state))

    def restore_prepared(self, prepared, *, notify=False):
        """Adopt a single-use verified preparation without replacing subscribers."""
        if not isinstance(prepared, _PreparedRegistryRestore) or prepared.consumed:
            raise ValueError("Shared video preparation is unavailable or already consumed")
        if set(prepared.state) != set(self._RESTORE_FIELDS):
            raise ValueError("Shared video preparation fields changed")
        if _prepared_content_guard(prepared.state) != prepared.content_guard:
            raise ValueError("Shared video preparation changed after verification")
        state = prepared.state
        # Drop the token's references before notifying callbacks. Re-entrant or
        # second installation cannot attach two mutable registries to this data.
        prepared.consumed = True
        prepared.state = {}
        for name in self._RESTORE_FIELDS:
            setattr(self, name, state[name])
        self._notify_restored(notify=notify)

    def _notify_restored(self, *, notify):
        self._publication_evidence = {}
        for dataset in self.datasets.values():
            for callback in tuple(self._dataset_listeners):
                callback(dataset)
        if notify:
            self._changed()
        else:
            self.revision += 1
