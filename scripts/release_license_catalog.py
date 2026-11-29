"""Build the offline notice catalog from the local checkout or staged portable."""
from __future__ import annotations

import hashlib
import json
import os
import re
from html import escape
from pathlib import Path
from urllib.parse import quote


def build_catalog(root: Path, *, portable: bool) -> None:
    root = root.resolve()
    collection = root / ("source/third-party" if portable else "licensing/build-candidate-20261101")
    target = root / "licenses"
    target.mkdir(exist_ok=True)
    if portable:
        # Older bundles also expose these source pages from the Help directory.
        for page in (root / "app/licensing").rglob("THIRD_PARTY_SOURCES.md"):
            directory = Path(os.path.relpath(collection, page.parent)).as_posix()
            page.write_text(
                "# Third-party sources\n\n"
                f"Browse the [source archives]({directory}/sources/) or open the "
                f"[inventory with SHA-256 checksums]({directory}/source-archives.json).\n",
                encoding="utf-8",
            )
    documents = {}
    paths = set()

    def register(path, title=None):
        if path in paths or not path.is_file():
            return
        paths.add(path)
        relative = path.relative_to(root).as_posix()
        raw = path.read_bytes()
        if b"\0" in raw:
            return
        digest = hashlib.sha256(raw).hexdigest()
        if digest not in documents:
            try:
                raw.decode("utf-8-sig")
                encoding = "utf-8-sig"
            except UnicodeDecodeError:
                try:
                    raw.decode("cp1252")
                    encoding = "cp1252"
                except UnicodeDecodeError:
                    encoding = "latin1"
            documents[digest] = dict(title=title or relative, path=relative, encoding=encoding,
                                     sha256=digest, origins=[])
        documents[digest]["origins"].append(relative)

    for name, title in [("LICENSE_SCOPE.md","Software and study permissions"),("LICENSE","Apache License 2.0"),("NOTICE","IMUlyzer NOTICE")]:
        register(root/name, title)
    register(root / "docs/MESA_LLVM_NOTICES.txt", "Mesa llvmpipe and LLVM (Qt software OpenGL renderer)")
    if portable:
        for entry in json.loads((root/"terms/recipient-terms.json").read_text("utf-8"))["documents"]:
            register(root/entry["path"], entry["title"])
    else:
        register(root/"docs/GPU_RECIPIENT_TERMS.md", "Optional runtime terms")
        register(root/"docs/GPU_LIBRARY_REPLACEMENT.md", "Library sources and replacement")
    folders = [collection/x for x in ("profiles","native-notices","source-notices","embedded-notices","embedded-native-notices","retained-evidence","terms/vendor")]
    if portable:
        folders += [root/"app",root/"neural/profiles"]
    for folder in folders:
        for p in sorted(folder.rglob("*")):
            if not p.is_file() or p.suffix.lower() in {".dll",".pyd",".exe",".zip",".gz",".bz2",".whl",".json",".pyc",".py",".pdf"}:
                continue
            parts = p.relative_to(folder).parts
            if "licensing" in parts:  # generated Help mirror of older inventories
                continue
            is_notice = (re.search(r"license|licence|notice|copyright|copying|authors|acknowledg|patents",p.name,re.I)
                         or any(x.lower() in {"licenses","license","build_licenses"} for x in parts)
                         or folder.name in {"native-notices","source-notices","embedded-notices","embedded-native-notices","vendor"}
                         or "python-openssl-review" in parts and p.name=="README.md")
            if is_notice:
                register(p)
    source_dir = (collection/"sources").relative_to(root).as_posix()
    data = dict(schema=1,sources=source_dir,documents=list(documents.values()))
    (target/"catalog.json").write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n","utf-8")
    links = []
    for row in documents.values():
        href = "../"+quote(row["path"])
        if row["encoding"] not in {"utf-8-sig","utf-8"}:
            name = row["sha256"]+".html"
            content = (root/row["path"]).read_text(row["encoding"])
            (target/name).write_text('<meta charset="utf-8"><pre style="white-space:pre-wrap">'+escape(content)+'</pre>',"utf-8")
            href = name
        links.append(f'<li><a href="{href}">{escape(row["title"])}</a><details><summary>Component locations</summary><ul>'+
                     "".join("<li>"+escape(x)+"</li>" for x in row["origins"])+"</ul></details></li>")
    (target/"INDEX.html").write_text('<!doctype html><meta charset="utf-8"><title>IMUlyzer licenses</title><h1>IMUlyzer licenses</h1>'+
        f'<p><a href="../{quote(source_dir)}/">Library source archives</a></p><ul>'+"\n".join(links)+"</ul>","utf-8")

