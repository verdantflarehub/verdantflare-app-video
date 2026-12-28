"""Validate Google, Grok and FAL video calls before attaching them to a task."""
from uuid import UUID

from ..channel_errors import channel_error
from .budget_catalog import decode_receipt


def confirmed(rec):
    return True if rec.runtime_task_id and (rec.runtime_stage in {
        "remote_pending", "remote_queued", "remote_running", "collecting", "collect_retry", "completed"
    } or (rec.error or {}).get("accepted") is True) else None


def call_receipt(response, rec, source, *, submitting=False, model_id=None, account=None):
    status = response.status_code
    if source == "fal" and len(response.content) > 65536:
        raise ValueError("oversized_call_response")
    body = decode_receipt(response)
    if not body:
        raise ValueError("invalid_call_response")
    if status != 200:
        if not response.is_error:
            raise ValueError("unexpected_call_status")
        error = channel_error(body, source=source, http_status=status)
        # A failed lookup says nothing about the original submission.
        error.accepted = confirmed(rec)
        if submitting:
            detail = body.get("error")
            code = detail.get("code") if isinstance(detail, dict) else detail
            if (not isinstance(code, str) or not code or code == "idempotency_conflict"
                    or body.get("call_id") or body.get("accepted", False) is not False
                    or body.get("state", "rejected") != "rejected"
                    or isinstance(detail, dict) and detail.get("accepted", False) is not False):
                raise ValueError("ambiguous_submission")
            if (status in {400, 401, 403, 404, 422, 429}
                    or source == "fal" and status == 402
                    or status == 409 and code == "budget_exceeded"
                    or body.get("accepted") is False and body.get("state") == "rejected"):
                error.accepted = False
        raise error

    call_id = body.get("call_id")
    account = account or (rec.provider_state or {}).get("channel_account_id")
    if (type(body.get("schema_version")) is not int or body["schema_version"] != 1
            or not isinstance(call_id, str) or str(UUID(call_id)) != call_id
            or rec.runtime_task_id and call_id != rec.runtime_task_id
            or body.get("task_id") != rec.video_task_id
            or body.get("model_id") != (model_id or rec.request["model"])
            or body.get("media") != "video" or body.get("operation") != "generate"
            or account and body.get("account_id") != account):
        raise ValueError("wrong_video_call")

    expected = {"acceptance_unknown": None, "rejected": False, "queued": True,
                "in_queue": True, "in_progress": True, "completed": True, "failed": True}
    state = body.get("state")
    if (state not in expected or body["accepted"] is not expected[state]
            or confirmed(rec) and body["accepted"] is not True):
        raise ValueError("inconsistent_call_state")
    return body
