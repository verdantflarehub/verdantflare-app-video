"""Compatibility with pre-migration Video orders. Never send old limits."""

LIMITS = ("budget_limit", "budget_unit", "price_ceiling", "budget_per_call", "total_budget",
          "points", "platform_points", "budget", "quote_id", "approval", "approved",
          "approval_id", "budget_approved")
UPGRADE = "Update the client and use video.budget."


def workflow_control(params):
    """Reject obsolete controls before route-specific option parsing can discard them."""
    if isinstance(params, dict):
        for field in LIMITS:
            if field in params:
                return field
    return None


def unsupported_h3_option(args):
    """These options cannot be represented by the H3 operator request."""
    return next((field for field in ("workflow_params", "upscale", "channel_account_id", "resolution")
                 if args.get(field) is not None), None)


def submitted(record):
    return bool(record.runtime_task_id or record.dispatched_at or
                record.runtime_stage in {"submitting", "submission_unknown", "remote_pending", "collecting"} or
                (record.provider_state or {}).get("submission_intent"))


def reject_pending(tasks, record):
    """Only finalize a known unsent order. Never overwrite a concurrent receipt."""
    state = record.provider_state or {}
    nested = (workflow_control(record.request.get("workflow_params"))
              or workflow_control(state.get("workflow_params")))
    for field in LIMITS:
        if field in state or field in record.request or field == nested:
            # Old Flow stored a null placeholder even when no limit was given.
            if (record.service == "google-flow" and field == "budget_limit" and
                    field != nested and field not in state and record.request[field] is None):
                continue
            with tasks.task_lock(record.video_task_id, purpose="write"):
                current = tasks.get(record.video_task_id)
                if (current.status != "queued" or submitted(current)
                        or current.runtime_stage != record.runtime_stage
                        or current.input_digest != record.input_digest):
                    return current
                return tasks.update(current, status="failed", runtime_stage="failed", error={
                    "code": "unsupported_parameter", "field": field, "message": UPGRADE,
                    "source": current.service, "accepted": False, "retryable": False,
                })
    return None
