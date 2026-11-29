"""UI-independent, revisioned experiment sessions; no pickle or external-file deletion.

CURRENT.json is the commit point. Failed writes may leave unreferenced revision
directories, but can never promote a partially written snapshot. A crashed writer's
lock is deliberately not stolen automatically. Recordings/checkpoints referenced
by payloads are never opened, copied or removed by this module.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import tempfile
import uuid
import zipfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath


class SessionStoreError(RuntimeError):
    """A session operation could not safely complete."""


class SessionConflictError(SessionStoreError):
    """Another writer or a newer saved revision prevents this write."""


class SessionCorruptError(SessionStoreError):
    """Saved data failed structural or integrity validation."""


MAX_JSON_BYTES = 64 * 1024**2
MAX_LEGACY_PAYLOAD_BYTES = 512 * 1024**2


def default_session_root() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", str(Path.home() / ".local" / "share")))
    return base / "CervicalIMULab" / "sessions"


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _json_bytes(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2).encode("utf-8")


def _atomic_json(path: Path, value: object) -> None:
    data = _json_bytes(value)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temp.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def _read_json(path: Path, *, max_bytes: int | None = None) -> dict:
    try:
        if _linked(path):
            raise SessionCorruptError(f"Linked JSON document: {path.name}")
        if path.stat().st_size > (MAX_JSON_BYTES if max_bytes is None else max_bytes):
            raise SessionCorruptError(f"Oversized JSON document: {path.name}")
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict):
            raise ValueError("Expected JSON object")
        return value
    except (OSError, ValueError) as exc:
        raise SessionCorruptError(f"Cannot read {path.name}: {exc}") from exc


def _linked(path: Path) -> bool:
    return path.is_symlink() or getattr(path, "is_junction", lambda: False)()


def _safe_relative(name: str) -> Path:
    pure = PurePosixPath(name)
    reserved = {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
    if (
        not name
        or "\\" in name
        or ":" in name
        or pure.is_absolute()
        or any(ord(c) < 32 for c in name)
        or any(p in (".", "..", "") for p in name.split("/"))
        or any(p.rstrip(" .") != p or p.split(".")[0].upper() in reserved for p in pure.parts)
    ):
        raise SessionCorruptError(f"Unsafe archive/artifact path: {name!r}")
    return Path(*pure.parts)


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _inventory(directory: Path) -> dict:
    files = {}
    for path in sorted(directory.rglob("*")):
        if _linked(path):
            raise SessionCorruptError("Session artifacts cannot contain symlinks or junctions")
        if path.is_file():
            relative = path.relative_to(directory).as_posix()
            _safe_relative(relative)
            if relative != "manifest.json":
                files[relative] = {"size": path.stat().st_size, "sha256": _hash(path)}
        elif not path.is_dir():
            raise SessionCorruptError("Session artifacts must be ordinary files")
    return files


class SessionStore:
    SCHEMA_VERSION = 1
    MAX_ARCHIVE_BYTES = 20 * 1024**3
    MAX_ARCHIVE_FILES = 100_000

    def __init__(self, root: Path | str | None = None):
        self.root = Path(root) if root is not None else default_session_root()
        self.root.mkdir(parents=True, exist_ok=True)
        self.root = self.root.resolve()
        (self.root / "items").mkdir(exist_ok=True)

    @contextmanager
    def _writer(self) -> Iterator[None]:
        lock = self.root / ".writer.lock"
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError as exc:
            raise SessionConflictError(
                "Session library is locked by another writer; a crashed writer's "
                "lock requires explicit recovery after checking no app is saving."
            ) from exc
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump({"pid": os.getpid(), "started_at": _now()}, stream)
            yield
        finally:
            lock.unlink(missing_ok=True)

    def _directory(self, session_id: str) -> Path:
        try:
            if str(uuid.UUID(session_id)) != session_id:
                raise ValueError()
        except (ValueError, TypeError, AttributeError) as exc:
            raise SessionStoreError("Invalid session ID") from exc
        directory = self.root / "items" / session_id
        if _linked(directory) or _linked(directory.parent):
            raise SessionStoreError("Linked session directories are not permitted")
        return directory

    def get_record(self, session_id: str) -> dict:
        directory = self._directory(session_id)
        record = _read_json(directory / "session.json")
        if record.get("session_id") != session_id or record.get("schema_version") != self.SCHEMA_VERSION:
            raise SessionCorruptError("Session identity/schema mismatch")
        if not all(
            isinstance(record.get(key), str) for key in ("name", "template", "created_at", "updated_at")
        ) or not all(type(record.get(key)) is bool for key in ("archived", "trashed")):
            raise SessionCorruptError("Invalid session metadata")
        record = dict(record)
        record["revision"] = 0
        pointer = directory / "CURRENT.json"
        if pointer.exists():
            current = _read_json(pointer)
            revision = current.get("revision")
            if type(revision) is not int or revision < 1:
                raise SessionCorruptError("Invalid current revision")
            if not isinstance(current.get("saved_at"), str):
                raise SessionCorruptError("Invalid current revision timestamp")
            record.update(revision=revision, updated_at=current["saved_at"])
        return record

    def list_sessions(self, include_archived: bool = False, include_trash: bool = False) -> list[dict]:
        records = []
        for directory in (self.root / "items").iterdir():
            if directory.name.startswith("."):
                continue
            try:
                record = self.get_record(directory.name)
            except SessionStoreError:
                continue  # Broken items are never opened or mutated by listing.
            if (include_archived or not record["archived"]) and (include_trash or not record["trashed"]):
                records.append(record)
        return sorted(records, key=lambda r: r["updated_at"], reverse=True)

    @staticmethod
    def _name(name: str) -> str:
        if not isinstance(name, str) or not name.strip() or len(name.strip()) > 200:
            raise SessionStoreError("Session name must contain 1–200 characters")
        return name.strip()

    def library_diagnostics(self) -> list[dict]:
        """Read-only metadata problems, including entries normal listing omits.

        This lightweight check is not a replacement for snapshot hash validation
        when opening. No repair, lock stealing or directory deletion is performed.
        """
        problems = []
        for directory in (self.root / "items").iterdir():
            if directory.name.startswith("."):
                continue
            try:
                record = self.get_record(directory.name)
                if record["revision"]:
                    manifest = directory / "snapshots" / f"{record['revision']:08d}" / "manifest.json"
                    if not manifest.is_file():
                        raise SessionCorruptError("Current revision manifest is missing")
            except (SessionStoreError, OSError) as exc:
                problems.append({"session_id": directory.name, "path": str(directory), "error": str(exc)})
        pointer = self.root / "last_saved.json"
        if pointer.exists():
            try:
                session_id = _read_json(pointer)["session_id"]
                self.get_record(session_id)
            except (SessionStoreError, OSError, KeyError) as exc:
                problems.append({"session_id": None, "path": str(pointer), "error": str(exc)})
        return problems

    def _create(self, name: str, template: str) -> dict:
        session_id = str(uuid.uuid4())
        directory = self._directory(session_id)
        directory.mkdir()
        (directory / "snapshots").mkdir()
        record = {
            "schema_version": self.SCHEMA_VERSION,
            "session_id": session_id,
            "name": self._name(name),
            "template": template,
            "revision": 0,
            "created_at": _now(),
            "updated_at": _now(),
            "archived": False,
            "trashed": False,
        }
        _atomic_json(directory / "session.json", record)
        return record

    def create_session(self, name: str, template: str = "combined") -> dict:
        self._name(name)
        with self._writer():
            return self._create(name, template)

    def _validate_snapshot(self, directory: Path, session_id: str, revision: int) -> dict:
        if _linked(directory) or _linked(directory.parent):
            raise SessionCorruptError("Linked snapshot directory")
        manifest = _read_json(directory / "manifest.json")
        if (
            manifest.get("schema_version") != self.SCHEMA_VERSION
            or manifest.get("session_id") != session_id
            or manifest.get("revision") != revision
        ):
            raise SessionCorruptError("Snapshot schema/identity/revision mismatch")
        if _inventory(directory) != manifest.get("files"):
            raise SessionCorruptError("Snapshot file inventory or SHA-256 validation failed")
        if "payload.json" not in manifest["files"]:
            raise SessionCorruptError("Snapshot has no payload")
        return manifest

    def _deduplicate(self, staging: Path, previous: Path, files: dict) -> None:
        """Hard-link byte-identical, immutable owned artifacts where supported.

        The public API never edits snapshot files in place. JSON and manifest
        files remain independent; failed link creation leaves the staged copy.
        """
        for relative, info in files.items():
            if relative == "payload.json":
                continue
            source = previous / _safe_relative(relative)
            target = staging / _safe_relative(relative)
            if (
                not source.is_file()
                or _linked(source)
                or source.stat().st_size != info["size"]
                or _hash(source) != info["sha256"]
            ):
                continue
            temporary = target.with_name(f".dedup-{uuid.uuid4().hex}")
            try:
                os.link(source, temporary)
                os.replace(temporary, target)
            except OSError:
                pass  # Unsupported filesystem/permissions: retain the ordinary copy.
            finally:
                temporary.unlink(missing_ok=True)

    def _save(
        self,
        session_id: str,
        payload: dict,
        artifact_writer: Callable[[Path], None] | None,
        expected_revision: int | None,
    ) -> dict:
        record = self.get_record(session_id)
        if record["trashed"] or record["archived"]:
            raise SessionStoreError("Restore/unarchive this session before saving")
        if expected_revision is not None and expected_revision != record["revision"]:
            raise SessionConflictError("Session has a newer saved revision; reload before saving")
        if not isinstance(payload, dict):
            raise SessionStoreError("Session payload must be a dictionary")
        _json_bytes(payload)  # Reject unsupported/NaN values before touching artifacts.
        directory = self._directory(session_id)
        snapshots = directory / "snapshots"
        if _linked(snapshots):
            raise SessionStoreError("Linked snapshot directory")
        revision = record["revision"] + 1
        while (snapshots / f"{revision:08d}").exists():
            revision += 1  # Never overwrite orphaned revisions from an interrupted commit.
        staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=directory))
        try:
            if artifact_writer:
                artifact_writer(staging)
            # Artifact capture may populate the payload after the initial check.
            # Never commit a new snapshot that the ordinary reader would reject.
            if len(_json_bytes(payload)) > MAX_JSON_BYTES:
                raise SessionStoreError("Session metadata exceeds the JSON safety limit; "
                                        "large measurements must be stored as artifacts. "
                                        "Previous save retained.")
            if (staging / "payload.json").exists() or (staging / "manifest.json").exists():
                raise SessionStoreError("Artifact writer used reserved payload/manifest names")
            _atomic_json(staging / "payload.json", payload)
            saved_at = _now()
            manifest = {
                "schema_version": self.SCHEMA_VERSION,
                "session_id": session_id,
                "revision": revision,
                "parent_revision": record["revision"],
                "saved_at": saved_at,
                "files": _inventory(staging),
            }
            if record["revision"]:
                previous = snapshots / f"{record['revision']:08d}"
                self._validate_snapshot(previous, session_id, record["revision"])
                self._deduplicate(staging, previous, manifest["files"])
            _atomic_json(staging / "manifest.json", manifest)
            self._validate_snapshot(staging, session_id, revision)
            os.replace(staging, snapshots / f"{revision:08d}")
            _atomic_json(directory / "CURRENT.json", {"revision": revision, "saved_at": saved_at})
            result = self.get_record(session_id)
            try:
                _atomic_json(self.root / "last_saved.json", {"session_id": session_id})
            except OSError as exc:
                # CURRENT already committed. Never report the data save as failed
                # and induce a stale-revision retry because only startup state failed.
                result["startup_restore_warning"] = f"Session saved; startup pointer was not updated: {exc}"
            return result
        finally:
            if staging.exists():
                shutil.rmtree(staging)

    def save_snapshot(
        self,
        session_id: str,
        payload: dict,
        artifact_writer: Callable[[Path], None] | None = None,
        expected_revision: int | None = None,
    ) -> dict:
        with self._writer():
            return self._save(session_id, payload, artifact_writer, expected_revision)

    def load_snapshot(self, session_id: str, revision: int | None = None, *, include_manifest=False):
        record = self.get_record(session_id)
        revision = record["revision"] if revision is None else revision
        if type(revision) is not int or revision < 1:
            raise SessionStoreError("Session has no saved snapshot")
        # An orphan is not part of committed history.
        if revision not in {item["revision"] for item in self.history(session_id)}:
            raise SessionStoreError("Revision is not in the committed session history")
        directory = self._directory(session_id) / "snapshots" / f"{revision:08d}"
        manifest = self._validate_snapshot(directory, session_id, revision)
        record.update(revision=revision, updated_at=manifest["saved_at"])
        # Older writers allowed large inline video registries. Read them only
        # after the snapshot inventory/hashes above pass, with a separate bound.
        result = (_read_json(directory / "payload.json", max_bytes=MAX_LEGACY_PAYLOAD_BYTES), directory, record)
        return (*result, manifest) if include_manifest else result

    def history(self, session_id: str) -> list[dict]:
        revision = self.get_record(session_id)["revision"]
        rows = []
        seen = set()
        while revision:
            if type(revision) is not int or revision < 1 or revision in seen:
                raise SessionCorruptError("Invalid snapshot history chain")
            seen.add(revision)
            manifest = _read_json(
                self._directory(session_id) / "snapshots" / f"{revision:08d}" / "manifest.json"
            )
            if manifest.get("session_id") != session_id or manifest.get("revision") != revision:
                raise SessionCorruptError("Snapshot history identity mismatch")
            rows.append({"revision": revision, "saved_at": manifest["saved_at"]})
            revision = manifest.get("parent_revision", 0)
        return rows

    def _edit_record(self, session_id: str, **changes) -> dict:
        with self._writer():
            record = self.get_record(session_id)
            record.update(changes)
            _atomic_json(self._directory(session_id) / "session.json", record)
            return self.get_record(session_id)

    def rename(self, session_id: str, name: str) -> dict:
        return self._edit_record(session_id, name=self._name(name))

    def archive(self, session_id: str, archived: bool = True) -> dict:
        return self._edit_record(session_id, archived=bool(archived))

    def trash(self, session_id: str) -> dict:
        return self._edit_record(session_id, trashed=True)

    def restore(self, session_id: str) -> dict:
        return self._edit_record(session_id, trashed=False, archived=False)

    def last_saved_session_id(self) -> str | None:
        pointer = self.root / "last_saved.json"
        if not pointer.exists():
            return None
        try:
            session_id = _read_json(pointer)["session_id"]
            record = self.get_record(session_id)
            return (
                session_id
                if record["revision"] and not record["trashed"] and not record["archived"]
                else None
            )
        except (SessionStoreError, KeyError):
            return None

    def set_last_saved_session(self, session_id: str) -> None:
        with self._writer():
            _, _, record = self.load_snapshot(session_id)
            if record["trashed"] or record["archived"]:
                raise SessionStoreError("Restore/unarchive this session before opening")
            _atomic_json(self.root / "last_saved.json", {"session_id": session_id})

    def save_recovery(self, session_id: str, payload: dict) -> None:
        with self._writer():
            record = self.get_record(session_id)
            if record["trashed"]:
                raise SessionStoreError("Cannot save recovery for a trashed session")
            _atomic_json(
                self._directory(session_id) / "recovery.json",
                {"base_revision": record["revision"], "saved_at": _now(), "payload": payload},
            )

    def load_recovery(self, session_id: str) -> dict | None:
        path = self._directory(session_id) / "recovery.json"
        return _read_json(path) if path.exists() else None

    def save_export_receipt(self, session_id: str, receipt: dict) -> None:
        """Journal an already-written export without revising scientific snapshots."""
        receipt_id = str(uuid.UUID(receipt["receipt_id"])).replace("-", "")
        with self._writer():
            if self.get_record(session_id)["trashed"]:
                raise SessionStoreError("Cannot record an export for a trashed session")
            directory = self._directory(session_id) / "export_receipts"
            if _linked(directory):
                raise SessionStoreError("Linked receipt directories are not permitted")
            directory.mkdir(exist_ok=True)
            path = directory / f"{receipt_id}.json"
            if path.exists():
                raise SessionConflictError("Export receipt already exists")
            _atomic_json(path, receipt)

    def load_export_receipts(self, session_id: str) -> list[dict]:
        directory = self._directory(session_id) / "export_receipts"
        if _linked(directory):
            raise SessionCorruptError("Linked receipt directory")
        if not directory.exists():
            return []
        receipts = []
        for path in directory.glob("*.json"):
            if _linked(path):
                raise SessionCorruptError("Linked export receipt")
            value = _read_json(path, max_bytes=4 * 1024**2)
            if (value.get("receipt_id") != path.stem or not isinstance(value.get("files"), list)
                    or not isinstance(value.get("file_hashes"), dict)
                    or not isinstance(value.get("at"), str)
                    or any(not isinstance(item, str) for item in value["files"])
                    or any(not isinstance(item, str) for item in value["file_hashes"].values())):
                raise SessionCorruptError("Invalid generated export receipt")
            receipts.append(value)
        return sorted(receipts, key=lambda value: value.get("at", ""))

    def clear_recovery(self, session_id: str) -> None:
        with self._writer():
            self._directory(session_id).joinpath("recovery.json").unlink(missing_ok=True)

    def duplicate(self, session_id: str, name: str | None = None, template_only: bool = False) -> dict:
        with self._writer():
            payload, source, original = self.load_snapshot(session_id)
            if template_only:
                from cervical_imu_lab.services.session_workflow import WORKFLOW_STEPS, settings_for_active_template

                # Only explicit settings are safe to inherit. The controller builds
                # a fresh workflow from template, not copied completion/evidence.
                payload = {
                    "schema_version": 1,
                    "settings": settings_for_active_template(payload.get("settings", {})),
                    "template": original["template"],
                    "template_required": [
                        key
                        for key, value in payload.get("workflow", {}).get("steps", {}).items()
                        if value.get("required") and key in WORKFLOW_STEPS
                    ],
                    "settings_only": True,
                }
            record = self._create(name or f"{original['name']} — copy", original["template"])

            def copy_artifacts(target: Path) -> None:
                if not template_only:
                    for child in source.iterdir():
                        if child.name not in ("payload.json", "manifest.json"):
                            if child.is_dir():
                                shutil.copytree(child, target / child.name)
                            else:
                                shutil.copy2(child, target / child.name)

            return self._save(record["session_id"], payload, copy_artifacts, 0)

    def export_session(
        self, session_id: str, destination: Path | str, *, include_history: bool = False
    ) -> Path:
        """Export the latest complete snapshot, optionally including saved revisions.

        Only the archived manifest's parent link is detached for a latest-only
        export. Local revision history and all artifacts in the snapshot remain
        unchanged, including retained scientific RUNs and video results.
        """
        destination = Path(destination)
        with self._writer():
            record = self.get_record(session_id)
            if not record["revision"]:
                raise SessionStoreError("Save the session before exporting")
            directory = self._directory(session_id)
            if destination.resolve().is_relative_to(self.root):
                raise SessionStoreError("Export destination must be outside the session library")
            revisions = (
                self.history(session_id) if include_history
                else [{"revision": record["revision"]}]
            )
            manifests = {}
            for row in revisions:
                manifests[row["revision"]] = self._validate_snapshot(
                    directory / "snapshots" / f"{row['revision']:08d}", session_id, row["revision"]
                )
            destination.parent.mkdir(parents=True, exist_ok=True)
            temp = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
            try:
                with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
                    for filename in ("session.json", "CURRENT.json"):
                        archive.write(directory / filename, filename)
                    for row in revisions:
                        snapshot = directory / "snapshots" / f"{row['revision']:08d}"
                        for path in snapshot.rglob("*"):
                            if path.is_file():
                                relative = path.relative_to(directory).as_posix()
                                if path == snapshot / "manifest.json" and not include_history:
                                    manifest = dict(manifests[row["revision"]])
                                    manifest["parent_revision"] = 0
                                    archive.writestr(relative, _json_bytes(manifest))
                                else:
                                    archive.write(path, relative)
                os.replace(temp, destination)
            finally:
                temp.unlink(missing_ok=True)
        return destination

    def import_session(self, zip_path: Path | str, name: str | None = None, *, checkpoint=None) -> dict:
        checkpoint = checkpoint or (lambda: None)
        with self._writer():
            staging = Path(tempfile.mkdtemp(prefix=".import-", dir=self.root / "items"))
            try:
                with zipfile.ZipFile(zip_path) as archive:
                    entries = archive.infolist()
                    if (
                        len(entries) > self.MAX_ARCHIVE_FILES
                        or sum(e.file_size for e in entries) > self.MAX_ARCHIVE_BYTES
                    ):
                        raise SessionStoreError("Session archive exceeds import limits")
                    names = set()
                    for entry in entries:
                        checkpoint()
                        _safe_relative(entry.orig_filename.rstrip("/"))
                        relative = _safe_relative(entry.filename.rstrip("/"))
                        normalized = relative.as_posix().casefold()
                        if normalized in names:
                            raise SessionCorruptError("Duplicate archive paths")
                        names.add(normalized)
                        mode = entry.external_attr >> 16
                        if stat.S_ISLNK(mode) or (stat.S_IFMT(mode) not in (0, stat.S_IFREG, stat.S_IFDIR)):
                            raise SessionCorruptError("Archive contains linked/special files")
                        target = staging / relative
                        if entry.is_dir():
                            target.mkdir(parents=True, exist_ok=True)
                        else:
                            target.parent.mkdir(parents=True, exist_ok=True)
                            with archive.open(entry) as src, target.open("xb") as dst:
                                shutil.copyfileobj(src, dst, length=1024 * 1024)
                original = _read_json(staging / "session.json")
                old_id = original.get("session_id")
                self._directory(old_id)  # Validate ID, never access its external files.
                if original.get("schema_version") != self.SCHEMA_VERSION:
                    raise SessionCorruptError("Unsupported session schema")
                current = _read_json(staging / "CURRENT.json")
                revision = current.get("revision")
                seen = set()
                verified_artifacts = set()
                while revision:
                    checkpoint()
                    if type(revision) is not int or revision < 1 or revision in seen:
                        raise SessionCorruptError("Invalid imported history")
                    seen.add(revision)
                    manifest = self._validate_snapshot(
                        staging / "snapshots" / f"{revision:08d}", old_id, revision
                    )
                    snapshot = staging / "snapshots" / f"{revision:08d}"
                    payload = _read_json(snapshot / "payload.json", max_bytes=MAX_LEGACY_PAYLOAD_BYTES)
                    if payload.get("result_graph"):
                        from .session_history import deep_verify_saved_history

                        relative = _safe_relative(payload["result_graph"])
                        if relative.as_posix() not in manifest["files"]:
                            raise SessionCorruptError("Imported result graph is not in snapshot manifest")
                        deep_verify_saved_history(
                            snapshot / relative, checkpoint=checkpoint,
                            verified_artifacts=verified_artifacts,
                        )
                    revision = manifest.get("parent_revision", 0)
                if not seen:
                    raise SessionCorruptError("Archive contains no saved revisions")
                new_id = str(uuid.uuid4())
                original.update(
                    session_id=new_id,
                    name=self._name(name or original["name"]),
                    archived=False,
                    trashed=False,
                    imported_from_session_id=old_id,
                    imported_runs_deep_verified=True,
                )
                _atomic_json(staging / "session.json", original)
                for revision in seen:
                    path = staging / "snapshots" / f"{revision:08d}" / "manifest.json"
                    manifest = _read_json(path)
                    manifest["session_id"] = new_id
                    _atomic_json(path, manifest)
                # Ignore no unexplained files: archives are a constrained data format.
                for child in staging.iterdir():
                    if child.name not in ("session.json", "CURRENT.json", "snapshots"):
                        raise SessionCorruptError("Unexpected file in session archive")
                for child in (staging / "snapshots").iterdir():
                    if child.name not in {f"{r:08d}" for r in seen}:
                        raise SessionCorruptError("Archive contains uncommitted snapshots")
                checkpoint()
                os.replace(staging, self._directory(new_id))
                return self.get_record(new_id)
            except (zipfile.BadZipFile, OSError, KeyError, TypeError) as exc:
                raise SessionCorruptError(f"Cannot import session: {exc}") from exc
            finally:
                if staging.exists():
                    shutil.rmtree(staging)
