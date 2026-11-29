"""Removed workspace state remains portable history, never active evidence."""

from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import shutil

import pytest
from test_fast_session_contract import _saved_with_results
from test_workspace_transaction import window  # noqa: F401

from cervical_imu_lab.services import RunMode
from cervical_imu_lab.persistence.session_history import RunHistoryCatalogue, RunHistoryDescriptor, load_session_graph, save_session_history
from cervical_imu_lab.persistence.tracking_bundle import save_tracking_bundle
from cervical_imu_lab.services.session_workflow import create_workflow, upgrade_workflow, workflow_progress
from cervical_imu_lab.ui.retired_workspace import DOMAIN, GRAPH, SETTINGS, VIEWS, RetiredWorkspace, validate_retired_envelope


def test_retired_workflow_is_preserved_without_granting_completion():
    workflow = create_workflow("full")
    assert not {"stage_k", "stage14"} & workflow["steps"].keys()
    historical = {"required": True, "status": "complete", "completion_fingerprint": "old-proof",
                  "completed_at": "2026-08-01", "completion_history": [{"fingerprint": "older-proof"}]}
    workflow["steps"]["stage_k"] = deepcopy(historical)
    workflow["steps"]["stage14"] = {**deepcopy(historical), "status": "in_progress"}
    before = deepcopy(workflow)
    migrated = upgrade_workflow(workflow)
    assert workflow == before
    assert migrated["retired_steps"] == {key: before["steps"][key] for key in ("stage_k", "stage14")}
    assert upgrade_workflow(migrated) == migrated
    assert workflow_progress(migrated) == workflow_progress(create_workflow("full"))


def test_retired_recovery_intent_is_separate_from_frozen_evidence(tmp_path):
    payload = {"domain": {"consolidated_views": {"publication": {"approval": "original"}}}}
    before = deepcopy(payload)
    retired = RetiredWorkspace(payload, {}, tmp_path)
    draft = {"settings": {"stage14": {"caption": "draft"}, "algorithm": {"active": True}},
             "consolidated_views": {"publication": {"settings_only": True}}}
    retired.retain_draft(draft)
    assert payload == before
    assert retired.views({}) == before["domain"]["consolidated_views"]
    kept = retired.domain({})["retired_workspace_draft"]
    assert kept == {"settings": {"stage14": {"caption": "draft"}},
                    "consolidated_views": draft["consolidated_views"]}


@pytest.mark.parametrize("artifact", ["../outside.zip", "workspace/other.zip"])
def test_retired_externalized_source_rejects_unsafe_or_ambiguous_declaration(tmp_path, artifact):
    with pytest.raises(ValueError):
        validate_retired_envelope({"consolidated_views": {"publication": {
            "auxiliary_sources_artifact": artifact}}}, tmp_path)
    with pytest.raises(ValueError):
        validate_retired_envelope({"consolidated_views": {"publication": {
            "auxiliary_sources_artifact": "workspace/publication_sources.zip", "auxiliary_sources": {}}}}, tmp_path)


@pytest.mark.parametrize("legacy", [False, True])
def test_historical_workspaces_open_resave_reopen_and_export_without_engines(window, tmp_path, legacy, monkeypatch):  # noqa: F811
    w = window
    session_id, payload, original_root, a, b = _saved_with_results(w)
    payload = deepcopy(payload)
    payload["settings"].update(stage_k={"historical": "validation"}, stage14={"historical": "publication"})
    shortcut = {"kind": "combo", "index": 1, "data": 1, "text": "Historical source"}
    payload["settings"]["imu_comparison"]["source_combo"] = shortcut
    payload["settings"]["_consolidated_controls"]["methods"]["comparison.source_combo"] = shortcut
    payload["domain"]["comparison_panel_hidden"]["source_card"] = True
    views = {"publication": {"schema": 3, "auxiliary_sources_artifact": "workspace/publication_sources.zip"},
             "publications2": {"schema": 1, "selected": "old-figure"},
             "validation_report": {"report_sha256": "1" * 64},
             "shape_diagnostics": {"selected": 0, "historical": True}}
    payload["domain"]["consolidated_views"].update(views)
    payload["domain"].update({
        "shape_diagnostics_artifact": "workspace/shape_diagnostics.zip",
        "validation_reports": {"history": ["1" * 64], "approvals": {"1" * 64: {"proof": "old"}}},
        "publications2_artifact": "workspace/publications2", "publication_preview": "workspace/publication_preview.png",
        "campaign_path": "Z:/unavailable-campaign", "campaign_summary": "Historical summary",
        "capstone": {"path": "Z:/unavailable/report.json", "sha256": "2" * 64},
        "generated_evidence": [{"role": "capstone_report", "original_path": "Z:/unavailable/report.json",
                                "artifact": "workspace/generated_evidence/0000/report.json", "sha256": "3" * 64}],
    })
    retired = {"required": True, "status": "complete", "completion_fingerprint": "original",
               "completed_at": "2026-08-01", "completion_history": [{"fingerprint": "prior"}]}
    payload["workflow"]["steps"].update(stage_k=deepcopy(retired), stage14=deepcopy(retired))
    graph = load_session_graph(original_root / payload["result_graph"], verify_all=False)
    catalogue = graph["runs"]
    archived_preview = replace(b, run_id="archived-only-unkept-preview", mode=RunMode.PREVIEW)
    graph["runs"] = {**dict(catalogue), archived_preview.run_id: archived_preview}
    graph.update(publication_sources=[("Historical", b.run_id)], publication_current_id=b.run_id,
                 stage_k_run_id=a.run_id, comparison_source_ids=[a.run_id, b.run_id, archived_preview.run_id])
    assets = {"workspace/shape_diagnostics.zip": b"Opaque retired shape evidence; must never decode",
              "workspace/publication_sources.zip": b"Opaque retired evidence; must never decode",
              "workspace/publication_preview.png": b"historical-preview",
              "workspace/publications2/generation.json": b'{"historical":"generation"}',
              "workspace/publications2/0000/figure.pdf": b"historical-pdf",
              "workspace/validation_reports/report.json": b'{"historical":"report"}',
              "workspace/generated_evidence/0000/report.json": b'{"historical":"capstone"}',
              "exports/0/file_000.pdf": b"historical-export"}
    payload["exports"] = [{"specification_sha256": "4" * 64, "mode": "diagnostic",
                           "files": ["exports/0/file_000.pdf"], "original_names": ["original-figure.pdf"],
                           "file_hashes": {"exports/0/file_000.pdf": sha256(b"historical-export").hexdigest()}}]
    old_graph = payload["result_graph"]
    if legacy:
        payload["schema"] = "cervical_imu_lab.workspace_session.v1"
        payload["result_graph"] = "workspace/results.zip"
        graph = {**graph, "runs": {key: catalogue.resolve(key) if isinstance(value, RunHistoryDescriptor) else value
                                   for key, value in graph["runs"].items()}}
        graph.pop("_history_catalogue", None)

    def write(target):
        for source in original_root.rglob("*"):
            relative = source.relative_to(original_root)
            if source.is_file() and relative.as_posix() not in {"payload.json", "manifest.json", old_graph}:
                destination = target / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, destination)
        if legacy:
            save_tracking_bundle(graph, target / payload["result_graph"])
        else:
            save_session_history({**graph, "runs": {key: value for key, value in graph["runs"].items()
                                                    if not isinstance(value, RunHistoryDescriptor)}},
                                 target / payload["result_graph"], previous=catalogue)
        for name, content in assets.items():
            destination = target / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(content)

    w.sessions.store.save_snapshot(session_id, payload, write, expected_revision=w.sessions.record["revision"])
    _, historical_root, _ = w.sessions.store.load_snapshot(session_id)
    original_bytes = {p.relative_to(historical_root): p.read_bytes() for p in historical_root.rglob("*") if p.is_file()}
    with monkeypatch.context() as guard:
        if not legacy:
            guard.setattr(RunHistoryCatalogue, "resolve", lambda *_: pytest.fail("Archived work resolved a RUN"))
        assert w.sessions.open(session_id)
        assert not any(hasattr(w, name) for name in ("stage_k_tab", "stage14_tab", "publications2_workspace"))
        assert w.sessions.workflow["retired_steps"] == {"stage_k": retired, "stage14": retired}
        assert w.sessions.save()
    saved, root, _ = w.sessions.store.load_snapshot(session_id)
    assert saved["exports"] == payload["exports"]
    assert saved["settings"]["imu_comparison"]["source_combo"] == shortcut
    assert saved["settings"]["_consolidated_controls"]["methods"]["comparison.source_combo"] == shortcut
    assert saved["domain"]["comparison_panel_hidden"]["source_card"] is True
    for keys, section in ((SETTINGS, "settings"), (DOMAIN, "domain")):
        for key in keys:
            assert saved[section].get(key) == payload[section].get(key)
    for key in VIEWS:
        assert saved["domain"]["consolidated_views"][key] == views[key]
    saved_graph = load_session_graph(root / saved["result_graph"], verify_all=False)
    assert archived_preview.run_id in saved_graph["runs"]
    assert archived_preview.run_id not in saved_graph["ledger_ids"]
    for key in GRAPH:
        assert saved_graph[key] == graph[key]
    for name, content in assets.items():
        assert (root / name).read_bytes() == content
    assert {p.relative_to(historical_root): p.read_bytes() for p in historical_root.rglob("*") if p.is_file()} == original_bytes
    assert w.sessions.open(session_id)
    archive = w.sessions.store.export_session(session_id, tmp_path / f"retired-{legacy}.zip")
    imported = w.sessions.store.import_session(archive)
    assert w.sessions.open(imported["session_id"])
    assert w.sessions.workflow["retired_steps"]["stage14"] == retired
    template = w.sessions.store.duplicate(session_id, template_only=True)
    assert w.sessions.open(template["session_id"])
    assert not w.sessions.workflow.get("retired_steps")
    assert w.sessions.save()
    fresh, fresh_root, _ = w.sessions.store.load_snapshot(template["session_id"])
    assert not SETTINGS & fresh["settings"].keys()
    assert not VIEWS & fresh["domain"]["consolidated_views"].keys()
    assert not DOMAIN & fresh["domain"].keys()
    assert "source_combo" not in fresh["settings"]["imu_comparison"]
    assert "comparison.source_combo" not in fresh["settings"]["_consolidated_controls"]["methods"]
    assert not GRAPH & load_session_graph(fresh_root / fresh["result_graph"]).keys()
    assert not fresh["exports"]
