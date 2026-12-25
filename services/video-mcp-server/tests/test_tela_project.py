import json
from types import SimpleNamespace

import httpx
import pytest

from app.artifact_output import uuid7
from app.tela_project import bind


def test_reference_recovery(tmp_path, monkeypatch):
    project = uuid7()
    actor = dict(user_id=uuid7(), organization_id=uuid7())
    version = dict(store_id=uuid7(), artifact_id=uuid7(), version_id=uuid7(), mime="video/mp4")
    state = dict(revision=uuid7(), files=[], write=False)
    commits = []
    monkeypatch.setenv("VIDEO_PROJECT_SERVICE_URL", "http://project.test")
    monkeypatch.setenv("VIDEO_PROJECT_SERVICE_TOKEN", "test")

    def handle(r):
        assert r.headers["X-User-Id"] == actor["user_id"]
        assert r.headers["X-Organization-Id"] == actor["organization_id"]
        req = json.loads(r.content)
        assert req["project_id"] == project
        if r.url.path == "/internal/v1/project/commit":
            commits.append(req)
            assert state["write"] and req["expected_revision_id"] == state["revision"]
            if len(commits) == 1:
                raise httpx.ReadTimeout("before commit")
            assert commits[0] == req
            state["files"] += [dict(f, file_id=uuid7()) for f in req["changes"]["upsert_files"]]
            state["revision"] = uuid7()
            raise httpx.ReadTimeout("lost receipt")
        assert r.url.path == "/internal/v1/project/open"
        return httpx.Response(200, json=dict(project_id=project, head_revision_id=state["revision"],
            revision_id=state["revision"], can_write=state["write"],
            manifest=dict(project_id=project, files=state["files"])))

    with httpx.Client(transport=httpx.MockTransport(handle)) as client:
        def run(task="one", check=False):
            bind(client, SimpleNamespace(root=tmp_path), actor, project, task,
                 "output", [version], check_only=check)

        with pytest.raises(PermissionError):
            run()
        state["write"] = True
        with pytest.raises(httpx.ReadTimeout):
            run()
        with pytest.raises(httpx.ReadTimeout):
            run()
        run()
        state["write"] = False
        run("reuse")
        run(check=True)
        assert len(commits) == 2 and len(state["files"]) == 1
        assert state["files"][0]["content_ref"]["version_id"] == version["version_id"]
        state.update(revision=uuid7(), files=[], write=True)
        for name in ("one", "reuse"):
            with pytest.raises(ValueError, match="conflict"):
                run(name)
        with pytest.raises(PermissionError):
            run(check=True)
        assert len(commits) == 2
