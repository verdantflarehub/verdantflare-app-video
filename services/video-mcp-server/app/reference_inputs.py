"""Bind video references to private cache entries and verify the actual tag order."""
import hashlib
import json
import sqlite3

from .image_source import import_station
from .imports import SHA256, UUID7

KINDS = {"images": ("Picture", 9), "videos": ("Video", 3), "audios": ("Audio", 3)}


def applies(executor, args):
    route = args.get("route") or executor.runtime_route
    if route not in ("h3-fasth3", "h3-singularity", "local", "h3", "h3-vdn"):
        return False
    if args.get("route") in (None, "local") and str(args.get("model")).strip().startswith("comfyui:"):
        return False
    refs = args.get("references")
    return refs is not None and not (isinstance(refs, dict) and not any(refs.values())
                                     and all(k in KINDS and v == [] for k, v in refs.items()))


def validate(refs, limits=None):
    if not isinstance(refs, dict) or set(refs) - KINDS.keys():
        raise ValueError("invalid_reference")
    if limits is None:
        limits = {**{k: v[1] for k, v in KINDS.items()}, "total": 12}
    total = 0
    for kind, items in refs.items():
        if not isinstance(items, list) or len(items) > limits[kind]:
            raise ValueError("invalid_reference")
        total += len(items)
        for item in items:
            if not isinstance(item, dict) or set(item) != {"artifact_id", "purpose"}:
                raise ValueError("invalid_reference")
            fixed, purpose = item["artifact_id"], item["purpose"]
            if (not isinstance(fixed, str) or not fixed.startswith("vfa1_") or not UUID7.fullmatch(fixed[5:])
                    or not isinstance(purpose, str) or not 1 <= len(purpose.strip()) <= 1000
                    or purpose.strip() == "first_frame" and (kind != "images" or purpose != "first_frame")
                    or purpose.strip() == "last_frame"):
                raise ValueError("invalid_reference")
    if total > limits.get("total", sum(limits.values())):
        raise ValueError("invalid_reference")


def bind(executor, authorize, args, *, cloud=False):
    refs, project = args["references"], args.get("project_id")
    if cloud:
        from .cloud_inputs import limits
        validate(refs, limits(executor, args))
    else:
        validate(refs)
    if any(value is not None and key.endswith("_artifact_id") for key, value in args.items()):
        raise ValueError("invalid_reference")
    local, expected = {}, []
    audio = 0
    for kind, (label, _) in KINDS.items():
        if kind not in refs:
            continue
        local[kind] = []
        for index, item in enumerate(refs[kind], 1):
            fixed, purpose = item["artifact_id"], item["purpose"].strip()
            key = hashlib.sha256(json.dumps([project, fixed, kind, purpose]).encode()).hexdigest()
            receipt = import_station(executor, authorize, project_id=project, artifact_id=fixed,
                                     image_task_id=None, source_content_ref=None, filename=None, size=None,
                                     sha256=None, purpose=purpose, idempotency_key="video-reference-" + key,
                                     expected_kind=kind[:-1])
            if receipt["status"] != "committed" or receipt.get("artifact_id") != fixed:
                raise ValueError("reference_unavailable")
            asset = receipt["artifact"]["artifact_id"]
            local[kind].append(dict(artifact_id=asset, purpose=purpose))
            if cloud:
                expected.append((asset, dict(artifact_id=fixed, purpose=purpose, role=kind,
                                             sha256=receipt["sha256"], size=receipt["size"])))
                continue
            if kind == "videos" and receipt["media"]["has_audio"]:
                audio += 1
                expected.append((asset, dict(artifact_id=fixed, tag=f"<Audio {audio}>", role="video_soundtrack")))
            if kind == "audios":
                audio += 1
                index = audio
            expected.append((asset, dict(artifact_id=fixed, purpose=purpose, tag=f"<{label} {index}>", role=kind)))
    return dict(args, references=local), expected


def admission_fields(payload):
    from .operator_forward import ENGINE_CLUSTER
    fields = {}
    digest = payload.get("input_digest")
    if isinstance(digest, str) and digest.startswith("sha256:") and SHA256.fullmatch(digest[7:]):
        fields["input_digest"] = digest
    if payload.get("operator_app_id") == ENGINE_CLUSTER:
        fields["operator_app_id"] = ENGINE_CLUSTER
        if payload.get("runtime_readiness") == "operator_managed":
            fields["runtime_readiness"] = "operator_managed"
        for key in ("wake_on_task", "submission_lookup", "runtime_verified"):
            if type(payload.get(key)) is bool:
                fields[key] = payload[key]
    return fields


def project_reply(payload, expected, preflight):
    keys = ("status", "project_id", "task_id", "video_task_id", "request_id", "route", "created_at",
            "can_submit", "paid", "gpu_verified", "requires_channel_account", "image_guidance", "audio_guidance")
    data = {k: payload[k] for k in keys if isinstance(payload.get(k), (str, int, float, bool))}
    if preflight:
        data.update(admission_fields(payload))
        # These fields are computed by the local H3 normalizer, never copied from a task receipt.
        for key in ("prompt", "reference_media", "resolved_output", "delivery_output", "postprocess",
                    "timeline_audio", "image_guides"):
            if key in payload:
                data[key] = payload[key]
    mapping = payload.get("reference_mapping")
    if mapping is None and not preflight:
        return data
    if not isinstance(mapping, list) or len(mapping) != len(expected):
        raise ValueError("reference_mapping_mismatch")
    data["reference_mapping"] = []
    for row, (asset, public) in zip(mapping, expected):
        if not isinstance(row, dict) or any(row.get(k) != v for k, v in dict(public, artifact_id=asset).items()):
            raise ValueError("reference_mapping_mismatch")
        data["reference_mapping"].append(public)
    return data


def history_images(imports, project, mapping):
    """Publish only committed Station bindings, preserving all image positions or none."""
    if not isinstance(project, str) or not UUID7.fullmatch(project) or not isinstance(mapping, list):
        return []
    result = []
    audio_index = 0
    for index, row in enumerate(mapping):
        if not isinstance(row, dict):
            return []
        role = row.get("role")
        if role == "video_soundtrack":
            # H3 emits the audio tag immediately before its owning video.
            audio_index += 1
            video = mapping[index + 1] if index + 1 < len(mapping) else None
            native = row.get("artifact_id")
            if (not isinstance(video, dict) or video.get("role") != "videos"
                    or not isinstance(native, str) or not native or video.get("artifact_id") != native
                    or row.get("tag") != f"<Audio {audio_index}>"):
                return []
            continue
        if role not in tuple(KINDS):
            return []
        if role == "audios":
            audio_index += 1
        if role != "images":
            continue
        native = row.get("artifact_id")
        if (len(result) >= KINDS["images"][1] or not isinstance(native, str)
                or row.get("tag", f"<Picture {len(result)+1}>") != f"<Picture {len(result)+1}>"):
            return []
        try:
            meta = imports.managed_binding(project, native)
        except (ValueError, sqlite3.Error):
            return []
        ref = meta.get("source_content_ref")
        version = ref.get("version_id") if isinstance(ref, dict) else None
        sha = meta.get("sha256")
        if (not isinstance(version, str) or not UUID7.fullmatch(version)
                or meta.get("station_id", "vfa1_" + version) != "vfa1_" + version
                or meta.get("media_type") not in ("image/png", "image/webp", "image/jpeg")
                or not isinstance(sha, str) or not SHA256.fullmatch(sha) or row.get("sha256", sha) != sha):
            return []
        result.append(dict(role="images", artifact_id="vfa1_" + version, sha256=sha))
    return result
