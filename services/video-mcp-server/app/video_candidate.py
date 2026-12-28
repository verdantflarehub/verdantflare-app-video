"""Explicit collection of an existing single-shot H3 result, never a submission."""
from __future__ import annotations

import os
import subprocess

from . import film_archive, h3_history, operator_forward
from .artifact_output import uuid7
from .delivery import project_head
from .imports import SHA256, UUID7


def invalid_candidate(project, revision, task, digest, direction, operation=None):
    for key, value in (("project_id", project), ("expected_revision_id", revision)):
        if not UUID7.fullmatch(value):
            return key
    if operation is not None and not UUID7.fullmatch(operation):
        return "operation_id"
    if not SHA256.fullmatch(digest):
        return "expected_sha256"
    if not h3_history._ID.fullmatch(task):
        return "task_id"
    if direction not in ("promo", "advertisement", "brand_film", "music_video"):
        return "direction"
    return None


def collect(executor, project, revision, operation, task, digest, direction, restricted):
    if not operation or invalid_candidate(project, revision, task, digest, direction, operation):
        raise ValueError("invalid_candidate")
    actor, head = project_head(executor.client, project, require_write=True)
    manifest = head["manifest"]
    if head["revision_id"] != revision:
        # Never rebase silently. project.commit_status resolves a lost receipt
        # using the same operation_id as commit_id.
        raise ValueError("project_revision_conflict")
    if (manifest.get("domain_documents") or manifest.get("selections")
            or h3_history.linked_runs(manifest) - {task}
            or any(f["role"] in ("video", "output") or f["path"].lower().startswith("production/")
                   or f["path"].lower().endswith((".mp4", ".mov", ".webm", "project-content.json"))
                   for f in manifest["files"])):
        raise ValueError("candidate_requires_review")

    row = h3_history.get(executor.tasks, task, read_client=executor.client)
    if (row.project_id != project or row.status != "succeeded" or not row.artifact_id
            or restricted(row)):
        raise PermissionError("project_access_denied")
    result = operator_forward.status(task, project_id=project)
    media = result.get("media") or {}
    frames = media.get("frames")
    if (result.get("task_id") != task or result.get("project_id") != project
            or result.get("status") != "succeeded" or result.get("route") != row.runtime_route
            or result.get("output_artifact_id") != row.artifact_id
            or result.get("artifact_id") != row.artifact_id
            or result.get("output_sha256") != digest or media.get("sha256") != digest
            or type(frames) is not int or not 1 <= frames <= 1440
            or any(type(media.get(k)) is not int or media[k] <= 0 for k in ("width", "height"))):
        raise ValueError("candidate_source_mismatch")
    try:
        receipt = film_archive.project_receipt(executor.artifacts, actor,
            {"project": project, "task": task, "write_id": operation, "expected_sha256": digest}, result, row)
    except PermissionError:
        raise
    except (subprocess.SubprocessError, OSError) as exc:
        raise RuntimeError("candidate_media_unavailable") from exc
    if receipt.get("sha256") != digest:
        raise ValueError("candidate_digest_mismatch")
    current, head = project_head(executor.client, project, require_write=True)
    if current != actor:
        raise PermissionError("project_access_denied")
    if head["revision_id"] != revision:
        raise ValueError("project_revision_conflict")
    endpoint = os.environ["VIDEO_PROJECT_SERVICE_URL"].rstrip("/") + "/internal/v1/project/video_candidate"
    headers = {"Authorization": "Bearer " + os.environ["VIDEO_PROJECT_SERVICE_TOKEN"],
               "X-User-Id": actor["user_id"], "X-Organization-Id": actor["organization_id"], "X-Request-Id": uuid7()}
    response = executor.client.post(endpoint, headers=headers, follow_redirects=False, timeout=40,
        json={"project_id": project, "expected_revision_id": revision, "operation_id": operation,
              "task_id": task, "direction": direction, "frames": frames, **receipt})
    response.raise_for_status()
    saved = response.json()
    updated = saved.get("manifest") or {}
    matches = [f for f in updated.get("files", []) if f.get("role") == "video"
               and f.get("content_ref") == receipt["media"] and f.get("path") == f"Candidates/{task}.mp4"]
    if (saved.get("project_id") != project or updated.get("project_id") != project
            or not UUID7.fullmatch(saved.get("revision_id") or "") or not updated.get("domain_documents")
            or task not in h3_history.linked_runs(updated) or len(matches) != 1
            or not UUID7.fullmatch(matches[0].get("file_id") or "") or saved.get("invalidated_selections")):
        raise RuntimeError("candidate_receipt_mismatch")
    return {"project_id": project, "revision_id": saved["revision_id"], "task_id": task,
            "file_id": matches[0]["file_id"], "status": "candidate", "sha256": digest,
            "artifact_id": "vfa1_" + receipt["media"]["version_id"], "commit_id": operation}
