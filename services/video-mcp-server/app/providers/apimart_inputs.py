"""Issue a temporary GET only for a pre-authorized, versioned reference object."""
import base64
import hashlib
import json
import os
import subprocess
from urllib.parse import urlsplit

from PIL import Image

from ..archive import S3Archive, ArchiveError, BotoCoreError, ClientError


def metadata(path, kind):
    if kind == "images":
        with Image.open(path) as image:
            info = dict(format=image.format.lower(), width=image.width, height=image.height)
            image.verify()
            return info
    if kind == "documents":
        with path.open("rb") as source:
            if not source.read(5) == b"%PDF-":
                raise ValueError("invalid_document")
        return {"format": "pdf"}
    result = subprocess.run(["ffprobe", "-v", "error", "-protocol_whitelist", "file", "-show_format",
                             "-show_streams", "-of", "json", str(path)],
                            timeout=30, capture_output=True, check=True)
    data = json.loads(result.stdout)
    fmt = data["format"]
    names = fmt["format_name"].split(",")
    info = dict(duration=float(fmt["duration"]), format=names[0])
    videos = [s for s in data["streams"] if s["codec_type"] == "video"]
    brand = fmt.get("tags", {}).get("major_brand", "").strip()
    if kind == "videos" and videos:
        info.update(width=videos[0]["width"], height=videos[0]["height"])
        if "mp4" in names:
            info["format"] = "mov" if brand == "qt" else "3gp" if brand.startswith("3g") else "mp4"
        elif "webm" in names:
            info["format"] = "webm"
    elif kind == "audios" and not videos and any(s["codec_type"] == "audio" for s in data["streams"]):
        if "m4a" in names:
            info["format"] = "m4a"
    else:
        raise ValueError("media_kind_mismatch")
    return info


def bind_inputs(executor, authorize, request):
    from ..image_source import import_station
    from ..imports import UUID7
    from .apimart import MODELS, PIX, limits

    model, project, refs = request["model"], request["project_id"], request["references"]
    if model not in MODELS or not isinstance(refs, dict):
        raise ValueError("invalid_references")
    cap = limits(model)
    total = 0
    for kind, items in refs.items():
        if (kind not in ("images", "videos", "audios", "documents")
                or not isinstance(items, list) or len(items) > cap[kind]):
            raise ValueError("invalid_references")
        total += len(items)
        if kind == "documents" and items:
            raise ValueError("document_resolution_unavailable")
        for item in items:
            if not isinstance(item, dict) or set(item) - {"artifact_id", "ref_name"}:
                raise ValueError("invalid_reference")
            asset = item.get("artifact_id")
            if not isinstance(asset, str) or not asset.startswith("vfa1_") or not UUID7.fullmatch(asset[5:]):
                raise ValueError("invalid_reference")
            if "ref_name" in item and (model != PIX or request.get("mode") != "reference"
                                       or not isinstance(item["ref_name"], str) or not item["ref_name"].strip()):
                raise ValueError("invalid_reference")
    if total > cap["total"]:
        raise ValueError("invalid_references")

    bound = {}
    for kind, items in refs.items():
        for item in items:
            asset = item["artifact_id"]
            key = (project, kind, asset)
            if key in bound:
                continue
            receipt = import_station(executor, authorize, project_id=project, artifact_id=asset,
                image_task_id=None, source_content_ref=None, filename=None, size=None, sha256=None,
                expected_kind=kind[:-1], purpose="reference",
                idempotency_key="apimart-" + hashlib.sha256(json.dumps(key).encode()).hexdigest())
            if receipt.get("status") != "committed" or receipt.get("artifact_id") != asset:
                raise ValueError("reference_unavailable")
            bound[key] = receipt["artifact"]["artifact_id"]
    return bound


def resolve_input(store, project, kind, asset, *, local_id=None):
    record = store.get(local_id or asset, project)
    path = store.content_path(record)
    if path.is_symlink() or not 0 < record.size <= 100 * 1024**2 or record.size != path.stat().st_size:
        raise ValueError("invalid_reference_size")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256")
    if record.sha256 != digest.hexdigest():
        raise ValueError("reference_changed")
    # An explicitly provisioned outbox is required. Do not publish a project artifact implicitly.
    if os.getenv("APIMART_VIDEO_REFERENCE_EXPORT") != "versioned-s3":
        raise ValueError("reference_export_unavailable")
    try:
        archive = S3Archive.from_environment()
        key = f"apimart/references/{project}/{asset}/{record.sha256}"
        params = {"Bucket": archive.bucket, "Key": key}
        obj = archive.client.head_object(**params, ChecksumMode="ENABLED")
        if (obj.get("ChecksumSHA256") != base64.b64encode(digest.digest()).decode()
                or obj.get("ContentLength") != record.size or obj.get("VersionId") in (None, "", "null")):
            raise ValueError("reference_version_unavailable")
        url = archive.client.generate_presigned_url("get_object", Params={**params, "VersionId": obj["VersionId"]},
                                                     ExpiresIn=3600, HttpMethod="GET")
        if urlsplit(url).scheme != "https":
            raise ValueError("reference_export_unavailable")
        return dict(artifact_id=asset, version=obj["VersionId"], bytes=record.size, url=url, **metadata(path, kind))
    except (ArchiveError, BotoCoreError, ClientError, subprocess.SubprocessError, OSError) as exc:
        raise ValueError("reference_export_unavailable") from exc
