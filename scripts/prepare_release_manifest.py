"""Identify the 1.0.0 release inputs locally, before assembly and Windows qualification."""

import argparse
import json
import tempfile
import tomllib
import zipfile
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

from export_public_source import export as export_source
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from prepare_full_package import (
    APP,
    ARTWORK_POLICY,
    REPO,
    SID,
    article_selection,
    owned,
    parameter_selection,
    read,
    sha,
    write,
)


def verify(path, expected):
    if not path.is_file() or sha(path) != expected:
        raise ValueError(f"Missing or changed release input: {path}")


def public_results(inventory, article, parameters):
    policy = read(ARTWORK_POLICY)
    selection = read(inventory / "full-package-plan.json")["session"]
    session = APP / "Sessions Library/items" / SID
    current = read(session / "CURRENT.json")
    if current != selection["current"] or selection["session_id"] != SID:
        raise ValueError("The selected Public revision has changed")
    snapshot = session / "snapshots" / f"{current['revision']:08d}"
    verify(snapshot / "manifest.json", selection["snapshot_manifest_sha256"])
    verify(snapshot / "payload.json", selection["payload_sha256"])
    rows = read(inventory / "session-files.json")
    for row in rows:
        verify(owned(snapshot, row["path"]), row["sha256"])
    payload = read(snapshot / "payload.json")
    (run,) = read(snapshot / "workspace/history.json")["runs"]
    identity = run["identities"]["stage14.figure_result.v1"]
    if (run["run_id"], identity) != (policy["run_id"], policy["run_sha256"]):
        raise ValueError("The Public run and artwork selection disagree")
    for entry in article["figures"]:
        if "run_id" in entry and (
            entry["run_sha256"] != identity
            or set(entry["trial_ids"]) != set(run["trial_ids"])
            or entry["run_id"] != run["run_id"]
        ):
            raise ValueError("Article export has a different run or trial selection")
    videos = []
    for path in sorted(snapshot.rglob("video_annotation.json")):
        annotation = read(path)["annotation"]
        model = annotation["model3d_diagnostic"]
        artifact = model["artifact"]
        verify(owned(path.parent, artifact["path"]), artifact["sha256"])
        history = path.with_name("video_tracking_history.json")
        videos.append(
            dict(
                video=Path(annotation["source_video"]).name,
                video_sha256=annotation["source_video_sha256"],
                tracking_backend=annotation["tracking_backend"],
                tracking_history=history.relative_to(snapshot).as_posix(),
                tracking_history_sha256=sha(history),
                model3d=artifact,
            )
        )
    (methods,) = payload["comparisons"]
    with zipfile.ZipFile(snapshot / methods["artifact"]) as z:
        header = json.loads(z.read("header.json"))
    (timing,) = payload["domain"]["timing_sensitivity"]["results"]
    if header["state"] != "complete" or timing["run_id"] != run["run_id"] or len(videos) != 3:
        raise ValueError("Incomplete Public results")
    trajectories = parameter_selection(parameters)
    for name, checksum in trajectories.items():
        verify(owned(parameters, name), checksum)
    return dict(
        session_id=SID,
        revision=current["revision"],
        snapshot_manifest_sha256=selection["snapshot_manifest_sha256"],
        payload_sha256=selection["payload_sha256"],
        snapshot_files_verified=len(rows),
        snapshot_files={r["path"]: r["sha256"] for r in rows},
        run_id=run["run_id"],
        run_semantic_sha256=identity,
        processing=run["receipt"],
        trial_ids=run["trial_ids"],
        selected_branches=payload["video"]["imu_selection"]["selected_branch_ids"],
        videos=videos,
        methods={
            **methods,
            "sha256": sha(snapshot / methods["artifact"]),
            "records": header["record_count"],
            "parent": header["manifest"]["parent_run"],
        },
        timing=dict(trials=len(timing["trials"]), sha256=timing["result_sha256"]),
        native_parameter_files=trajectories,
    )


def dependencies(build, inventory):
    env = read(build / "environment-plan.json")
    profiles = {}
    for profile in ("application", "torch", "jax"):
        seed = build / f"{profile}-seed-manifest.json"
        data = read(seed)
        site = build / "environments" / profile / "Lib/site-packages"
        for row in data["files"]:
            verify(site / row["path"], row["sha256"])
        profiles[profile] = dict(
            lock_sha256=sha(build / "locks" / f"{profile}.txt"),
            seed_manifest_sha256=sha(seed),
            seeded_files_verified=len(data["files"]),
            components=data["components"],
        )
    seeded = {canonicalize_name(c["name"]): c["version"] for c in profiles["application"]["components"]}
    project = tomllib.loads((APP / "pyproject.toml").read_text("utf8"))["project"]
    lock = {}
    for line in (APP / "requirements-lock.txt").read_text("utf8").splitlines():
        if line.strip() and not line.startswith("#"):
            req = Requirement(line)
            lock[canonicalize_name(req.name)] = req
    additions = {}
    for spec in project["dependencies"]:
        req = Requirement(spec)
        name = canonicalize_name(req.name)
        if name in seeded and seeded[name] in req.specifier:
            if name in {"pypdf", "pypdfium2"} and seeded[name] not in lock[name].specifier:
                raise ValueError(f"Isolated PDF dependency differs from release lock: {name}")
            continue
        dist = metadata.distribution(req.name)
        if dist.version not in req.specifier or dist.version not in lock[name].specifier:
            raise ValueError(f"Unresolved application dependency: {spec}")
        files = {
            str(p): sha(Path(dist.locate_file(p)))
            for p in dist.files
            if "__pycache__" not in p.parts and p.suffix != ".pyc"
        }
        additions[name] = dict(
            version=dist.version,
            status="verified in article environment; refresh isolated build",
            installed_files=files,
        )
    models = []
    registrations = read(inventory / "tracking-runtime-inventory.json")["registrations"]
    for row in read(inventory / "tracking-package-plan.json")["registrations"]:
        if row["disposition"] == "required_full_tap":
            (item,) = [
                r
                for r in registrations
                if Path(r["registration"]).as_posix().endswith("/" + row["registration_relative"])
            ]
            verify(Path(item["registration"]), row["manifest_sha256_observed"])
            verify(Path(item["declared"]["checkpoint_path"]), row["checkpoint_sha256"])
            models.append(row)
    if len(models) != 8:
        raise ValueError("Expected eight selected TAP configurations")
    wheel_record = read(build / "application-installed.json")
    verify(owned(build / "wheels", wheel_record["wheel"]), wheel_record["sha256"])
    return dict(
        build_python=env["base_python"],
        application_wheel=wheel_record,
        profiles=profiles,
        application_lock_sha256=sha(APP / "requirements-lock.txt"),
        application_profile_deltas=additions,
        tracking_configurations=models,
        workflow_render_prerequisite="Chrome or Edge for headless Figure 2 SVG rendering",
    )


def analysis_components(export, article):
    path = export / "manifest.json"
    root = read(path)
    if root["article"]["figures"] != article["figures"]:
        raise ValueError("Analysis and Article export receipts disagree")
    components = {}
    for row in root["figures"]:
        folder = owned(export, row["directory"])
        for name, checksum in row["sha256"].items():
            verify(owned(folder, name), checksum)
        components[row["figure_id"]] = dict(directory=row["directory"], files=row["sha256"])
    for entry in article["figures"]:
        for fid in entry["components"]:
            if components[fid]["files"]["data.json"] != entry["source_data_sha256"]:
                raise ValueError(f"Manuscript data binding differs for {fid}")
    return dict(manifest_sha256=sha(path), components=components)


def prepare(args):
    dest = args.output.resolve()
    if dest.exists() or dest.is_relative_to(APP) or APP.is_relative_to(dest):
        raise ValueError("Use a new release-manifest directory outside the application tree")
    article = read(args.article_export / "Article/manifest.json")
    artwork = article_selection(args.approved_figures, args.article_export)
    for _, path, h in artwork:
        verify(path, h)
    results = public_results(args.inventory, article, args.parameter_results)
    analysis = analysis_components(args.article_export, article)
    inputs = read(args.inventory / "study-candidate-allowlist.json")["files"]
    for row in inputs:
        verify(owned(REPO, row["source_relative"]), row["sha256"])
    deps = dependencies(args.build_envs, args.inventory)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp) / "release"
        stage.mkdir()
        source = stage / "editable-source"
        export_source(APP, source, APP / "release/public-source-allowlist.json")
        sm = source / "SOURCE_MANIFEST.json"
        manifest = dict(
            schema="imulyzer.local-release-inputs.v1",
            version="1.0.0",
            prepared_utc=datetime.now(UTC).isoformat(),
            status="verified local release inputs",
            published=False,
            doi=None,
            source=dict(
                manifest="editable-source/SOURCE_MANIFEST.json",
                manifest_sha256=sha(sm),
                git_base=read(sm)["private_development_commit"],
                files=len(read(sm)["files"]),
                identity="per-file working tree bytes",
            ),
            public_results=results,
            analysis_export=analysis,
            study_inputs=inputs,
            dependencies=deps,
            local_input_locations={
                "public_snapshot": f"local app/Sessions Library/items/{SID}/snapshots/{results['revision']:08d}",
                "article_export": str(args.article_export.resolve()),
                "approved_artwork": str(args.approved_figures.resolve()),
                "parameter_results": str(args.parameter_results.resolve()),
                "inventory": str(args.inventory.resolve()),
                "isolated_seed_manifests_and_locks": str(args.build_envs.resolve()),
            },
            article_export=args.article_export.name,
            artwork_policy=read(ARTWORK_POLICY),
            article_files={n: h for n, _, h in artwork},
        )
        path = stage / "RELEASE_MANIFEST.json"
        write(path, manifest)
        (stage / "SHA256SUMS.txt").write_text(
            f"{sha(path)}  RELEASE_MANIFEST.json\n{sha(sm)}  editable-source/SOURCE_MANIFEST.json\n",
            encoding="utf8",
        )
        stage.rename(dest)
    print(dest / "RELEASE_MANIFEST.json", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in (
        "output",
        "approved-figures",
        "article-export",
        "parameter-results",
        "inventory",
        "build-envs",
    ):
        parser.add_argument("--" + option, type=Path, required=True)
    prepare(parser.parse_args())
