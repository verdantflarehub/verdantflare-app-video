"""Prepare a pinned first frame. Never submit, mutate approvals or infer crop consent."""
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps

from . import delivery, film_archive, image_source, singularity
from .artifact_output import uuid7
from .generation_route import direct_h3_error
from .imports import SHA256, UUID7
from .media_validation import MAX_IMAGE_PIXELS
from .regenerate import route_quality_profile


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _geometry(source, target):
    """Offsets and edge losses refer to integer pixels AFTER proportional resizing."""
    w, h = source
    tw, th = target
    if w * th == h * tw:
        return {"reuse" if source == target else "resize": {"resized": list(target)}}
    choices = {}
    for fit, scale in (("center_crop", max(tw / w, th / h)), ("pad", min(tw / w, th / h))):
        sw, sh = round(w * scale), round(h * scale)
        if min(sw, sh) < 1 or sw * sh > MAX_IMAGE_PIXELS:
            continue
        dx, dy = abs(tw - sw), abs(th - sh)
        choices[fit] = dict(resized=[sw, sh], left=dx // 2, top=dy // 2,
                            right=dx - dx // 2, bottom=dy - dy // 2)
        if fit == "pad":
            choices[fit]["fill"] = "#000000"
    if not choices:
        raise ValueError("frame_fit_unavailable")
    return choices


def _write(image, target, fit, geometry, path):
    mode = "RGBA" if image.has_transparency_data else "RGB"
    scaled = image.convert(mode).resize(tuple(geometry["resized"]), Image.Resampling.LANCZOS)
    if fit == "pad":
        result = Image.new(mode, target, geometry["fill"])
        result.paste(scaled, (geometry["left"], geometry["top"]))
    elif fit == "center_crop":
        x, y = geometry["left"], geometry["top"]
        result = scaled.crop((x, y, x + target[0], y + target[1]))
    else:
        result = scaled
    # Do not carry over EXIF orientation, thumbnails or other source metadata.
    profile = image.info.get("icc_profile") if image.mode in ("RGB", "RGBA") else None
    result.info.clear()
    result.save(path, format="PNG", icc_profile=profile)
    with Image.open(path) as check:
        check.load()
        if check.size != target:
            raise ValueError("frame_fit_unavailable")


def invalid_frame(project_id, artifact_id, source_sha256, route, model, quality_profile,
                  aspect_ratio, duration_seconds):
    if not UUID7.fullmatch(project_id):
        return "project_id"
    if not artifact_id.startswith("vfa1_") or not UUID7.fullmatch(artifact_id[5:]):
        return "artifact_id"
    if not SHA256.fullmatch(source_sha256):
        return "source_sha256"
    if route != "h3-singularity":
        return "route"
    if quality_profile != route_quality_profile(route):
        return "quality_profile"
    error = direct_h3_error(route, model, "first frame", duration_seconds, aspect_ratio,
                            {"images": [{"artifact_id": artifact_id}]}, None)
    return error[0] if error else None


def prepare(executor, ratings, *, project_id, artifact_id, source_sha256, route, model,
            quality_profile, aspect_ratio, duration_seconds, fit="auto", plan_digest="", decision_ref=""):
    if invalid_frame(project_id, artifact_id, source_sha256, route, model, quality_profile,
                     aspect_ratio, duration_seconds):
        raise ValueError("invalid_request")
    actor = delivery.authorize(executor.client, project_id, require_write=True)

    def recheck():
        if delivery.authorize(executor.client, project_id, require_write=True) != actor:
            raise PermissionError("project_access_denied")

    key = hashlib.sha256(json.dumps([project_id, artifact_id, "first_frame"]).encode()).hexdigest()
    try:
        receipt = image_source.import_station(
            executor, delivery.authorize, project_id=project_id, artifact_id=artifact_id,
            image_task_id=None, source_content_ref=None, filename=None, size=None, sha256=None,
            purpose="first_frame", idempotency_key="video-frame-" + key, ratings=ratings,
            expected_digest=source_sha256, max_bytes=32 * 1024 * 1024)
        if (receipt["status"] != "committed" or receipt.get("artifact_id") != artifact_id
                or receipt["sha256"] != source_sha256):
            raise ValueError("image_source_mismatch")
        store = executor.artifacts
        original = store.get(receipt["artifact"]["artifact_id"], project_id)
        with store.content_path(original).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != source_sha256:
                raise ValueError("image_source_mismatch")
            stream.seek(0)
            with Image.open(stream) as raw:
                if raw.width * raw.height > MAX_IMAGE_PIXELS or getattr(raw, "n_frames", 1) != 1:
                    raise ValueError("frame_fit_unavailable")
                image = ImageOps.exif_transpose(raw)
        output = singularity.output_spec(aspect_ratio, duration_seconds,
                                         {"width": image.width, "height": image.height})
        target = output["width"], output["height"]
        # The worker will resolve adaptive a second time from the delivered frame.
        # Some wide inputs cross a rounding boundary when snapped to the H3 grid.
        check = singularity.output_spec(aspect_ratio, duration_seconds, output)
        if (check["width"], check["height"]) != target:
            raise ValueError("frame_canvas_unstable")
        options = _geometry(image.size, target)
        plan = dict(project_id=project_id, source_artifact_id=artifact_id, source_sha256=source_sha256,
                    source_size=list(image.size), route=route, model=model, quality_profile=quality_profile,
                    image_guidance="first_frame", resolved_output=output, options=options)
        plan["plan_digest"] = _digest(["frame-fit-v1", actor["organization_id"], plan])
        recheck()
        if "reuse" in options or "resize" in options:
            if fit != "auto" or plan_digest or decision_ref:
                raise ValueError("frame_decision_mismatch")
            fit = next(iter(options))
            if fit == "reuse":
                return dict(plan, status="ready", fit=fit, artifact_id=artifact_id, sha256=source_sha256,
                            size=receipt["size"], mime=original.media_type)
        elif fit == "auto" and not plan_digest and not decision_ref:
            return dict(plan, status="decision_required")
        elif (fit not in options or plan_digest != plan["plan_digest"]
              or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._:-]{0,95}", decision_ref)):
            raise ValueError("frame_decision_mismatch")

        # Station deduplicates generation originals by run/output. Retain the parent
        # version and operation in the durable source even if the reply is lost.
        signature = _digest([plan["plan_digest"], fit, decision_ref, actor["user_id"]])
        run = f"fit.{artifact_id[5:]}.{fit}.{target[0]}x{target[1]}.{signature[:48]}"
        with TemporaryDirectory(dir=store.root) as work:
            path = Path(work) / "derived.png"
            _write(image, target, fit, options[fit], path)
            with path.open("rb") as data:
                digest = hashlib.file_digest(data, "sha256").hexdigest()
            row = dict(project=project_id, task=run, write_id=uuid7(), sha256=digest, size=path.stat().st_size)
            recheck()
            with film_archive._client() as client:
                ref = film_archive.upload(client, actor, row, lambda: path, mime="image/png")
            fixed = "vfa1_" + ref["version_id"]
            if fixed == artifact_id:
                raise ValueError("image_source_mismatch")
        recheck()
        return dict(plan, status="ready", artifact_id=fixed, sha256=digest, fit=fit,
                    decision_ref=decision_ref, derivation_id=run, size=row["size"], mime="image/png")
    except PermissionError:
        raise
    except (KeyError, OSError, sqlite3.Error, Image.DecompressionBombError) as exc:
        raise ValueError("frame_fit_unavailable") from exc
