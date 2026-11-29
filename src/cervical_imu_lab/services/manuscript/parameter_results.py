"""Install and consume saved, run-bound native parameter trajectories (no estimator rerun)."""

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from itertools import product
from pathlib import Path

import numpy as np

from ...persistence.session_store import default_session_root
from .data import DIRECTIONS


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def store():
    if packaged := os.environ.get("IMULYZER_PARAMETER_RESULTS_ROOT"):
        return Path(packaged)
    return default_session_root().parent / "article-parameter-results"


def snapshot(folder):
    receipt = json.loads((folder / "parameter_reproduction_receipt.json").read_text(encoding="utf-8"))
    provenance = json.loads((folder / "provenance.json").read_text(encoding="utf-8"))
    settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    if (
        receipt.get("status") != "PASS_COMPLETE"
        or receipt["run_id"] != provenance["run_id"]
        or receipt["run_artifact_sha256"] != provenance["artifact_sha256"]
        or not receipt.get("source_run_and_raw_files_unchanged")
    ):
        raise ValueError("Parameter reproduction receipt does not match the saved run")
    expected = list(product((1.5, 3.0, 6.0), (0.0, 0.2, 0.5), (1.5, 3.0, 6.0)))
    if (
        [(s["tau_acc_s"], s["spatial_lambda"], s["huber_deg"]) for s in settings] != expected
        or [s["id"] for s in settings] != [f"P{i:02d}" for i in range(1, 28)]
        or [s["id"] for s in settings if s["nominal"]] != ["P14"]
        or settings != receipt["settings"]
    ):
        raise ValueError("Parameter grid does not match the saved 27-setting reproduction")
    identity = provenance["publication_sha256"]
    if len(identity) != 64 or any(c not in "0123456789abcdef" for c in identity):
        raise ValueError("Invalid parameter source identity")
    return receipt, provenance, settings


def install(source, root=None):
    """Retain the original per-setting native arrays and receipts under the run identity."""
    source = Path(source)
    receipt, provenance, settings = snapshot(source)
    root = store() if root is None else Path(root)
    root.mkdir(parents=True, exist_ok=True)
    dest = root / provenance["publication_sha256"]
    if dest.exists():
        prior, saved, _ = snapshot(dest)
        if prior != receipt or saved != provenance:
            raise ValueError("Different parameter evidence already installed for this run")
        for s in settings:
            if digest(dest / "native" / (s["id"] + ".npz")) != receipt["output_hashes"][s["id"]]:
                raise ValueError("Previously installed trajectory checksum mismatch")
        return dest
    with tempfile.TemporaryDirectory(dir=root) as temp:
        payload = Path(temp) / "results"
        (payload / "native").mkdir(parents=True)
        for name in ("provenance.json", "parameter_reproduction_receipt.json", "settings.json"):
            shutil.copyfile(source / name, payload / name)
        for s in settings:
            name = s["id"] + ".npz"
            path = payload / "native" / name
            shutil.copyfile(source / "native" / name, path)
            if digest(path) != receipt["output_hashes"][s["id"]]:
                raise ValueError(f"Native parameter trajectory checksum mismatch: {name}")
        payload.rename(dest)
    return dest


def parameter_panels(bundle, cancel, root=None):
    from concurrent.futures import CancelledError

    folder = (store() if root is None else Path(root)) / bundle.provenance["run_sha256"]
    if not folder.is_dir():
        raise ValueError(
            "No saved parameter trajectories installed for this run. "
            "Import the native parameter results with imulyzer-import-parameter-results."
        )
    receipt, provenance, settings = snapshot(folder)
    if (
        provenance["run_id"] != bundle.provenance["run_id"]
        or provenance["publication_sha256"] != bundle.provenance["run_sha256"]
        or not set(bundle.provenance["dataset_sha256"]).issubset(provenance["dataset_sha256"])
    ):
        raise ValueError("Parameter and video source identities differ from the selection")
    changes = {}
    for s in settings:
        if cancel.is_set():
            raise CancelledError()
        path = folder / "native" / (s["id"] + ".npz")
        if digest(path) != receipt["output_hashes"][s["id"]]:
            raise ValueError(f"Native trajectory checksum mismatch: {s['id']}")
        with np.load(path, allow_pickle=False) as arrays:
            for t in bundle.trials:
                key = t.trial_id
                pos = arrays[key + "__positions"].copy()[..., :2]
                pos -= pos[:, :1]
                tt = arrays[key + "__time_s"]
                if (
                    pos.shape != t.imu.shape
                    or not np.isfinite(pos).all()
                    or not arrays[key + "__valid"].all()
                    or not np.allclose(tt - tt[0], t.extras["native_time_relative_s"], atol=1e-9, rtol=0)
                    or not np.allclose(pos[0], t.imu[0], atol=1e-7, rtol=0)
                    or (s["nominal"] and not np.allclose(pos, t.imu, atol=1e-7, rtol=0))
                ):
                    raise ValueError(f"Unmatched native trajectory: {s['id']}, {key}")
                uv = t.video - t.video[0]
                error = (pos - pos[0]) - uv
                nominal = (t.imu - t.imu[0]) - uv

                def scores(e):
                    return np.array(
                        [np.sqrt(np.mean(np.sum(e[:, 1:] ** 2, axis=-1))), np.linalg.norm(e[-1, -1])]
                    )

                changes[s["id"], key] = scores(error) - scores(nominal)
    panels = []
    for index, metric in enumerate(("video_rms_change_mm", "s1_endpoint_D_change_mm")):
        for direction in DIRECTIONS:
            ids = [t.trial_id for t in bundle.trials if t.direction == direction]
            y = np.array([[changes[s["id"], key][index] for s in settings] for key in ids])
            panels.append(
                dict(
                    direction=direction,
                    ids=ids,
                    metric=metric,
                    y=y,
                    q=np.quantile(y, [0.25, 0.5, 0.75], axis=0),
                )
            )
    return settings, panels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="Saved parameter reproduction with receipts and native NPZ trajectories"
    )
    print(install(parser.parse_args().directory))


if __name__ == "__main__":
    main()
