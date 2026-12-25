import hashlib

import httpx
import pytest

from app import tela_inputs
from app.artifact_output import uuid7
from app.artifacts import ArtifactStore


def test_fixed_roles_and_reauthorization(tmp_path, monkeypatch):
    data = b"image-bytes"
    actor = dict(user_id="user", organization_id="org")
    version = dict(organization_id="org", source={"project_id": "p"}, store_id=uuid7(), artifact_id=uuid7(),
                   version_id=uuid7(), mime="image/png", size=len(data), sha256=hashlib.sha256(data).hexdigest())
    fixed = "vfa1_" + version["version_id"]
    args = dict(first=fixed, last=fixed, reference_8=fixed)
    calls = []
    revoked = False

    def handle(req):
        assert req.headers["X-Project-Id"] == "p"
        assert req.headers["X-User-Id"] == actor["user_id"]
        calls.append(req.method)
        if revoked:
            return httpx.Response(403)
        if req.method == "POST":
            assert req.url.path.endswith("/media/resolve")
            return httpx.Response(200, json=version)
        assert req.url.path.endswith("/" + fixed + "/content")
        return httpx.Response(200, content=data, headers={"Content-Type": version["mime"]})

    monkeypatch.setenv("VIDEO_ARTIFACT_SERVICE_URL", "http://station.test")
    monkeypatch.setenv("VIDEO_ARTIFACT_SERVICE_TOKEN", "test")
    monkeypatch.setattr(tela_inputs, "_client", lambda: httpx.Client(transport=httpx.MockTransport(handle)))
    store = ArtifactStore(tmp_path)
    for bad in ("art_native", "https://example.invalid", {"blob": "data"}, "vfa1_bad"):
        with pytest.raises(ValueError):
            tela_inputs.resolve(store, actor, "p", dict(first=bad))
    assert calls == []
    native = tela_inputs.resolve(store, actor, "p", args)
    assert len(set(native.values())) == 1
    assert tela_inputs.resolve(store, actor, "p", args) == native
    assert calls == ["POST", "GET", "POST"]
    with pytest.raises(ValueError):
        tela_inputs.resolve(store, actor, "p", dict(audio_16=fixed))
    store.content_path(store.get(native["first"], "p")).write_bytes(b"bad")
    with pytest.raises(ValueError, match="cache_hash"):
        tela_inputs.resolve(store, actor, "p", args)
    monkeypatch.setattr(store, "get", lambda *_: pytest.fail("cache read before authorization"))
    version["source"]["project_id"] = "other"
    with pytest.raises(ValueError):
        tela_inputs.resolve(store, actor, "p", args)
    version["source"]["project_id"] = "p"
    assert tela_inputs.resolve(store, actor, "p", args, admitted=native, restore=False) == native
    with pytest.raises(ValueError, match="identity_mismatch"):
        tela_inputs.resolve(store, actor, "p", args, admitted=dict(native, last="art_replaced"))
    with pytest.raises(ValueError, match="roles"):
        tela_inputs.resolve(store, actor, "p", args, admitted={})
    revoked = True
    for restore in (False, True):
        with pytest.raises(PermissionError):
            tela_inputs.resolve(store, actor, "p", args, admitted=native, restore=restore)
    with pytest.raises(PermissionError):
        tela_inputs.resolve(store, actor, "p", args)
