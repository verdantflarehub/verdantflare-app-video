"""Pin Tela media to Project revisions without copying or replacing files."""
from contextlib import closing
import json
import os
import sqlite3

from .artifact_output import uuid7
from .delivery import _open_project
from .imports import UUID7
from .tela_inputs import _EXTENSIONS


def _files(result, project):
    manifest = result.get("manifest") or {}
    if (result.get("project_id") != project or manifest.get("project_id") != project
            or not UUID7.fullmatch(result.get("revision_id") or "")
            or not isinstance(manifest.get("files"), list)):
        raise ValueError("invalid_tela_project")
    return manifest["files"]


def _missing(files, targets):
    existing = [f["content_ref"] for f in files if UUID7.fullmatch(f.get("file_id") or "")]
    return [f for f in targets if f["content_ref"] not in existing]


def bind(client, store, actor, project, task, slot, versions, *, check_only=False):
    targets = []
    for version in versions:
        ref = {k: version[k] for k in ("store_id", "artifact_id", "version_id")}
        if not all(UUID7.fullmatch(v) for v in ref.values()):
            raise ValueError("invalid_tela_reference")
        mime = version["mime"]
        path = "Tela/" + ref["version_id"] + _EXTENSIONS[mime]
        targets.append(dict(content_ref=ref, path=path, role=mime.split("/")[0]))
    targets.sort(key=lambda f: f["path"])
    if not targets:
        return

    def head():
        _, response = _open_project(client, project, actor, require_write=False)
        data = response.json()
        files = _files(data, project)
        if data.get("head_revision_id") != data["revision_id"]:
            raise ValueError("invalid_tela_head")
        return data, files

    data, files = head()
    missing = _missing(files, targets)
    if check_only:
        if missing:
            raise PermissionError("tela_reference_removed")
        return
    if missing and data.get("can_write") is not True:
        raise PermissionError("tela_project_write_denied")

    # Freeze even a no-op. A retry must never re-add a removed project file.
    key = actor["organization_id"], project, task, slot
    identity = json.dumps([actor["user_id"], targets], sort_keys=True)
    request = dict(project_id=project, expected_revision_id=data["revision_id"],
                   commit_id=uuid7(), changes=dict(upsert_files=missing))
    with closing(sqlite3.connect(store.root / ".film-receipts.db", timeout=10)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS tela_project_refs (
            org TEXT, project TEXT, task TEXT, slot TEXT, identity TEXT, request TEXT,
            PRIMARY KEY(org,project,task,slot))""")
        db.execute("INSERT INTO tela_project_refs VALUES(?,?,?,?,?,?) ON CONFLICT DO NOTHING",
                   (*key, identity, json.dumps(request)))
        previous, raw = db.execute(
            "SELECT identity,request FROM tela_project_refs WHERE org=? AND project=? AND task=? AND slot=?",
            key).fetchone()
        if previous != identity:
            raise ValueError("tela_project_binding_changed")
        request = json.loads(raw)
    if not missing:
        return
    if request["expected_revision_id"] != data["revision_id"] or request["changes"]["upsert_files"] != missing:
        raise ValueError("tela_project_revision_conflict")
    paths = {f["path"].casefold() for f in files}
    if any(f["path"].casefold() in paths for f in missing):
        raise ValueError("tela_project_path_conflict")
    headers = {"Authorization": "Bearer " + os.environ["VIDEO_PROJECT_SERVICE_TOKEN"],
               "X-User-Id": actor["user_id"], "X-Organization-Id": actor["organization_id"],
               "X-Request-Id": uuid7()}
    url = os.environ["VIDEO_PROJECT_SERVICE_URL"].rstrip("/") + "/internal/v1/project/commit"
    response = client.post(url, headers=headers, json=request, timeout=30)
    response.raise_for_status()
    saved = response.json()
    if (saved.get("invalidated_selections") != [] or saved.get("revision_id") == data["revision_id"]
            or _missing(_files(saved, project), targets) or _missing(head()[1], targets)):
        raise ValueError("tela_project_receipt_mismatch")
