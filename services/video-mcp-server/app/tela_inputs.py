"""Resolve fixed Tela references before entering the native operator."""
import hashlib
import json
import os

from .artifact_output import uuid7
from .artifacts import ArtifactError, ArtifactNotFound
from .image_source import _check, _client
from .imports import SHA256, UUID7

_IMAGES = {"image/png", "image/jpeg", "image/webp"}
_EXTENSIONS = {"image/png": ".png", "image/jpeg": ".jpg", "image/webp": ".webp",
               "audio/wav": ".wav", "video/mp4": ".mp4"}
_ROLES = {"first": _IMAGES, "last": _IMAGES, "mask": {"image/png", "video/mp4"}}
for role, count, types in (("reference", 8, _IMAGES), ("source", 16, {"video/mp4"}), ("audio", 16, {"audio/wav"})):
    for index in range(1, count + 1):
        _ROLES[role if index == 1 else f"{role}_{index}"] = types


def resolve(store, actor, project, arguments, *, admitted=None, restore=True, resolved_versions=None):
    if admitted is not None and (set(admitted) != set(arguments) or not set(arguments) <= _ROLES.keys()):
        raise ValueError("invalid_tela_roles")
    args = dict(arguments)
    refs = {}
    for key, value in args.items():
        if type(value) not in (str, int, float):
            raise ValueError("invalid_tela_argument")
        if key in _ROLES:
            if not isinstance(value, str) or not value.startswith("vfa1_") or not UUID7.fullmatch(value[5:]):
                raise ValueError("fixed_tela_input_required")
            refs.setdefault(value, []).append(key)
    if not refs:
        return args

    url = os.environ["VIDEO_ARTIFACT_SERVICE_URL"].rstrip("/") + "/v2/artifacts/media/"
    token = os.environ["VIDEO_ARTIFACT_SERVICE_TOKEN"]

    def headers():
        return {"Authorization": "Bearer " + token, "X-Project-Id": project,
                "X-User-Id": actor["user_id"], "X-Organization-Id": actor["organization_id"],
                "X-Request-Id": uuid7(), "Accept-Encoding": "identity"}

    versions = {}
    with _client() as client:
        # Check every role before opening even the first cached file.
        for fixed, keys in refs.items():
            resp = client.post(url + "resolve", headers=headers(), json={"project_id": project, "artifact_id": fixed})
            _check(resp)
            v = resp.json()
            if (not isinstance(v, dict) or not isinstance(v.get("source"), dict)
                    or v["source"].get("project_id") != project or v.get("organization_id") != actor["organization_id"]
                    or not all(isinstance(v.get(k), str) and UUID7.fullmatch(v[k])
                               for k in ("version_id", "artifact_id", "store_id"))
                    or v["version_id"] != fixed[5:] or type(v.get("size")) is not int or not 0 < v["size"] <= 1 << 30
                    or not isinstance(v.get("sha256"), str) or not SHA256.fullmatch(v["sha256"])
                    or not isinstance(v.get("mime"), str) or any(v["mime"] not in _ROLES[k] for k in keys)):
                raise ValueError("tela_input_mismatch")
            versions[fixed] = v
        if admitted is not None:
            for fixed, keys in refs.items():
                if any(admitted[k] != _native_id(project, versions[fixed]) for k in keys):
                    raise ValueError("tela_identity_mismatch")
        for fixed, v in versions.items():
            native = (_cache(store, client, url + fixed + "/content", headers, project, v)
                      if restore else _native_id(project, v))
            for key in refs[fixed]:
                args[key] = native
    if resolved_versions is not None:
        resolved_versions.extend(versions.values())
    return args


def _native_id(project, v):
    identity = json.dumps(["tela.station_input", v["organization_id"], project, v["store_id"], v["version_id"]])
    return "art_" + hashlib.sha256(identity.encode()).hexdigest()[:32]


def _cache(store, client, url, headers, project, v):
    native = _native_id(project, v)
    filename = "input" + _EXTENSIONS[v["mime"]]
    try:
        asset = store.get(native, project)
    except ArtifactNotFound:
        with client.stream("GET", url, headers=headers()) as response:
            _check(response)
            if (response.headers.get("Content-Type", "").split(";")[0] != v["mime"]
                    or response.headers.get("Content-Encoding", "identity") != "identity"):
                raise ValueError("tela_input_type")

            def chunks():
                total = 0
                for data in response.iter_bytes():
                    total += len(data)
                    if total > v["size"]:
                        raise ValueError("tela_input_size")
                    yield data
                if total != v["size"]:
                    raise ValueError("tela_input_size")

            try:
                asset = store.create_from_chunks(project_id=project, artifact_id=native, operation="tela.station_input",
                                                 filename=filename, media_type=v["mime"], chunks=chunks(),
                                                 expected_sha256=v["sha256"])
            except (ArtifactError, FileExistsError):
                # A concurrent caller may have published the same immutable cache entry.
                asset = store.get(native, project)
    if (asset.operation != "tela.station_input" or asset.filename != filename or asset.media_type != v["mime"]
            or asset.size != v["size"] or asset.sha256 != v["sha256"]):
        raise ValueError("tela_cache_mismatch")
    with store.content_path(asset).open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != v["sha256"]:
            raise ValueError("tela_cache_hash")
    return native
