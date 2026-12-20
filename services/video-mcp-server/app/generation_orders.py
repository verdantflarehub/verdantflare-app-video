"""Video generation orders. A Higgsfield request has one immutable output slot."""
from datetime import UTC, datetime
from fractions import Fraction
import re
import uuid

import httpx

from .channel_errors import ChannelError
from .tasks import TaskConflict


def event(kind, **facts):
    return dict(kind=kind, at=datetime.now(UTC).isoformat(), **facts)


def scope_headers(adapter, record):
    return {**adapter.headers(), "X-User-Id": record.authority["user_id"],
            "X-Organization-Id": record.authority["organization_id"], "X-Project-Id": record.project_id,
            "X-Binding-Id": record.request["binding_id"], "X-Remote-Id": record.runtime_task_id}


def finalize(tasks, record, media, ref, download):
    with tasks.task_lock(record.video_task_id, purpose="write"):
        current = tasks.get(record.video_task_id)
        state = dict(current.provider_state or {})
        if state.get("content_ref"):
            if state["content_ref"] != ref or current.media["sha256"] != media["sha256"]:
                raise TaskConflict("original_version_conflict")
            return current
        # Older gateways only exposed content after successful decode and validation.
        validation = media.get("validation", "passed")
        integrity = media.get("integrity", "passed")
        ok = validation == "passed" and integrity == "passed"
        state.update(content_ref=ref, download_path=download, next_poll_at=0)
        code = "media_contract_mismatch" if validation == "mismatch" else "media_validation_pending"
        receipt = event("validation", rule=record.service + "-v1", version_id=ref["version_id"],
                        validation=validation, integrity=integrity)
        return tasks._update_current(current, provider_state=state, media=media,
            order_events=[*current.order_events, receipt], status="succeeded" if ok else "failed",
            runtime_stage="completed" if ok else "original_only",
            error=None if ok else {"code": code, "message": code})


def snapshot(record):
    state = record.provider_state or {}
    facts = dict(state.get("channel_lifecycle") or {})
    ref = state.get("content_ref")
    media = record.media or {}
    stored = bool(ref and record.order_id)
    if record.service == "google-flow":
        accepted = state.get("accepted")
        facts.update(acceptance="accepted" if accepted is True else "rejected" if accepted is False else "unknown",
                     charged_credits=state.get("actual_credits"))
        if record.runtime_stage in {"collecting", "collection_failed"}:
            facts["generation"] = "completed"
    if stored:
        facts.update(collection="stored", generation="completed",
                     validation=media.get("validation", "passed"), integrity=media.get("integrity", "passed"))
    elif record.runtime_stage == "collection_failed":
        facts["collection"] = "failed"
    delivery = "unavailable"
    if stored and facts["integrity"] == "passed":
        delivery = "validated" if facts["validation"] == "passed" else "original_only"
    measured = {k: media[k] for k in ("width", "height", "duration_ms", "frame_rate",
                "ratio_error_px", "ratio_tolerance_px", "sha256", "size") if k in media}
    expected = {k: record.request[k] for k in ("resolution", "aspect_ratio", "duration_seconds")
                if k in record.request}
    if media.get("height") and media.get("width") and expected.get("aspect_ratio"):
        try:
            width = media["height"] * Fraction(expected["aspect_ratio"].replace(":", "/"))
            expected["width_at_measured_height"] = round(width)
            measured.setdefault("ratio_error_px", float(abs(media["width"] - width)))
        except (ValueError, ZeroDivisionError, TypeError):
            pass
    return dict(order_id=record.order_id, task_id=record.video_task_id, output_id=state.get("output_id", "0"),
                expected=expected, measured=measured,
                generation=facts.get("generation", "unknown"), collection=facts.get("collection", "unknown"),
                validation=facts.get("validation", "pending"), integrity=facts.get("integrity", "unverified"),
                delivery=delivery, content_ref=ref, events=record.order_events,
                quoted_credits=state.get("quoted_credits"), price_ceiling=record.request.get("price_ceiling"),
                charged_credits=facts.get("charged_credits"), refunded_credits=facts.get("refunded_credits"),
                cancellation=facts.get("cancellation", "unknown"), acceptance=facts.get("acceptance", "unknown"))


def failed(tasks, record):
    current = tasks.get(record.video_task_id)
    if (current.provider_state or {}).get("content_ref"):
        return current
    return tasks.update(current, status="failed", runtime_stage="collection_failed",
        order_events=[*current.order_events, event("collection_failed")],
        error={"code": "collection_failed", "message": "collection_failed"})


def observe(tasks, record, data):
    remote = data.get("remote_id")
    if record.runtime_task_id and remote != record.runtime_task_id:
        raise ValueError("gateway_identity_mismatch")
    facts = data.get("lifecycle")
    if not isinstance(facts, dict):
        return record
    state = dict(record.provider_state or {})
    allowed = ("acceptance", "generation", "collection", "integrity", "validation", "cancellation",
               "charged_credits", "refunded_credits")
    facts = {k: facts[k] for k in allowed if k in facts}
    if state.get("channel_lifecycle") == facts:
        return record
    state.update(channel_lifecycle=facts, quoted_credits=data.get("quoted_credits"))
    return tasks.update(record, provider_state=state,
                        order_events=[*record.order_events, event("channel", **facts)])


def revalidate(adapter, record, operation):
    # content_path authorizes this exact version and rehashes the saved bytes.
    adapter.content_path(record, original=True)
    media, req = record.media, record.request
    width, height, fps = media["width"], media["height"], media["frame_rate"]
    ratio = Fraction(req["aspect_ratio"].replace(":", "/"))
    diff = abs(width - height * ratio)
    aligned = (req["model"] == "grok_video_v15_lite" and width % 16 == height % 16 == 0
               and diff <= 8 and diff / (height * ratio) <= .01)
    if record.service == "google-flow":
        minimum = 1
    else:
        minimum = 1080 if req["resolution"] == "2K" else int(req["resolution"][:-1])
    passed = ((diff <= 2 or aligned) and min(width, height) >= minimum and
              abs(media["duration_ms"] / 1000 - req["duration_seconds"]) <= max(2 / fps, .5))
    if record.service == "google-flow":
        passed = (diff <= media["ratio_tolerance_px"] and
                  abs(media["duration_ms"] - req["duration_seconds"] * 1000) <= media["duration_tolerance_ms"])
    validation = "passed" if passed else "mismatch"
    receipt = event("validation", operation_id=operation, rule="video-v1", validation=validation,
                    version_id=record.provider_state["content_ref"]["version_id"], ratio_error_px=float(diff))
    return adapter.executor.tasks.update(record, media={**media, "validation": validation},
        order_events=[*record.order_events, receipt], status="succeeded" if passed else "failed",
        runtime_stage="completed" if passed else "original_only",
        error=None if passed else {"code": "media_contract_mismatch", "message": "media_contract_mismatch"})


def action(adapter, task_id, kind, operation):
    if kind not in {"recover", "revalidate"} or not isinstance(operation, str) or not re.fullmatch("[0-9a-f]{32}", operation):
        raise ValueError("invalid_order_action")
    tasks = adapter.executor.tasks
    with tasks.task_lock(task_id):
        record = tasks.get(task_id)
        actor = adapter.authorize_record(record)
        if (record.service != adapter.route or actor["user_id"] != record.authority["user_id"]
                or record.request.get("gateway_profile") != adapter.profile
                or (record.service == "higgsfield" and record.request.get("binding_id") != adapter.binding)):
            raise PermissionError("order_scope_mismatch")
        for prior in record.order_events:
            if prior.get("operation_id") == operation:
                if prior["kind"] != ("recover" if kind == "recover" else "validation"):
                    raise TaskConflict("operation_conflict")
                return snapshot(record)
        if kind == "revalidate":
            if not (record.provider_state or {}).get("content_ref"):
                raise TaskConflict("original_not_ready")
            return snapshot(revalidate(adapter, record, operation))
        state = record.provider_state or {}
        if state.get("content_ref"):
            return snapshot(record)
        if record.service == "google-flow":
            if (not record.order_id or record.runtime_stage != "collection_failed"
                    or not re.fullmatch("[0-9a-f]{32}", record.runtime_task_id)
                    or state.get("accepted") is not True):
                raise TaskConflict("recovery_unavailable")
            record = tasks.update(record, order_events=[*record.order_events, event("recover", operation_id=operation)])
            from .providers.google_flow_artifact import collect
            try:
                return snapshot(collect(adapter, record, adapter.headers(record.project_id, actor)))
            except (OSError, ValueError, KeyError, TypeError, httpx.HTTPError):
                return snapshot(failed(tasks, record))
        if (record.status != "failed" or not record.runtime_task_id or
                str(uuid.UUID(record.runtime_task_id)) != record.runtime_task_id or
                record.runtime_stage not in {"media_rejected", "original_only", "collection_failed",
                                             "inspection_incomplete", "collecting"}):
            raise TaskConflict("recovery_unavailable")
        if not record.order_id and state.get("artifact_upload_id"):
            raise TaskConflict("legacy_upload_requires_reconciliation")
        record = tasks.update(record, order_events=[*record.order_events,
            event("recover", operation_id=operation, previous_stage=record.runtime_stage)])
        try:
            response = adapter.client.post(adapter.url + "/v1/jobs/" + task_id + "/recover",
                json={"operation_id": operation}, headers=scope_headers(adapter, record))
            response.raise_for_status()
            data = response.json()
            if (not isinstance(data, dict) or data.get("request_id") != task_id or data.get("binding_id") != adapter.binding
                    or data.get("remote_id") != record.runtime_task_id
                    or data["lifecycle"]["generation"] != "completed"):
                raise ValueError("gateway_identity_mismatch")
            if not record.order_id:
                record = tasks.update(record, order_id="video_order_" + uuid.uuid4().hex)
            record = observe(tasks, record, data)
            media = data["media"]
            if (not isinstance(media, dict) or media.get("integrity") != "passed" or media.get("validation") not in {"passed", "mismatch"}):
                raise ValueError("original_not_ready")
            from .providers.higgsfield_artifact import collect
            return snapshot(collect(adapter, record, media))
        except (ChannelError, httpx.HTTPError, OSError, ValueError, KeyError, TypeError):
            return snapshot(failed(tasks, record))


def capabilities(route):
    """Adapter features, independent of readiness or the caller's project rights."""
    name = route["route"]
    hf = name in {"higgsfield", "google-flow"}
    cancel = name == "comfyui" or name == "h3" or name.startswith("h3-")
    return {"track_original_request": hf, "cancel": cancel,
            "read_original": hf, "recover_in_dashboard": hf}


def receipt(record):
    if record.service not in {"higgsfield", "google-flow"}:
        return {}
    return {"order_id": record.order_id, "order": snapshot(record)}


def list_orders(records, selection):
    """Use one snapshot for counts, filters and pages. Attempts never add outputs."""
    groups = {}
    for record in records:
        if not record.order_id:
            continue
        entry = snapshot(record)
        group = groups.setdefault(record.order_id, {})
        group.setdefault(entry["output_id"], entry)
    rows = []
    for order_id, items in groups.items():
        outputs = list(items.values())
        failed = sum(o["collection"] in {"failed", "expired"} for o in outputs)
        mismatch = sum(o["validation"] == "mismatch" for o in outputs)
        readable = sum(o["delivery"] in {"validated", "original_only"} for o in outputs)
        if selection and not {"collection_failed": failed, "mismatch": mismatch,
                              "partial": 0 < readable < len(outputs)}[selection]:
            continue
        rows.append(dict(order_id=order_id, outputs=outputs, output_count=len(outputs),
                         stored_count=sum(o["collection"] == "stored" for o in outputs),
                         readable_count=readable, validated_count=sum(o["delivery"] == "validated" for o in outputs),
                         recovery_count=failed, mismatch_count=mismatch))
    return rows
