from types import SimpleNamespace
from app.dashboard import Dashboard, CALLER


def test_organization_works_keep_other_creators_but_enforce_project_access(monkeypatch):
    actor = {"organization_id": "org", "user_id": "me"}
    monkeypatch.setenv("VIDEO_PROJECT_SERVICE_URL", "http://offline.invalid")
    monkeypatch.setenv("VIDEO_PROJECT_SERVICE_TOKEN", "test-only")
    def check(record, require_write):
        assert not require_write
        if record.project_id == "denied":
            raise PermissionError
    dash = SimpleNamespace(_authorize_record_for_caller=check)
    records = [SimpleNamespace(project_id=key, service="local", authority=authority,
                               provider_state=None, video_task_id="local-test")
               for key, authority in [("team", actor), ("team", dict(actor, user_id="peer")),
                                      ("team", dict(actor, organization_id="other")), ("denied", actor)]]
    token = CALLER.set(actor)
    try:
        assert Dashboard._filter_authorized_records(dash, records) == records[:2]
    finally:
        CALLER.reset(token)


def test_channel_read_checks_caller_and_keeps_write_scope(monkeypatch):
    import pytest
    from app.providers.membership import MembershipAccess
    from app.native_orders import check_actor
    viewer = {"organization_id": "org", "user_id": "reader"}
    record = SimpleNamespace(project_id="works", service="higgsfield", status="succeeded", video_task_id="task-1",
                             authority=dict(viewer, user_id="author"), order_id="one",
                             delivery=None, request={}, provider_state={"content_ref": {}})
    adapter = MembershipAccess()
    adapter.organization, adapter.members, adapter.route = "org", {"reader"}, "higgsfield"

    def project(operation, args, actor):
        assert operation == "open" and args["project_id"] == "works" and actor == viewer
        if args.get("require_write"):
            raise PermissionError
    monkeypatch.setattr(adapter, "project_request", project)
    monkeypatch.setattr("app.delivery.authorize", lambda *args, **kw: viewer)
    ctx = CALLER.set(viewer)
    try:
        assert adapter.authorize_record(record, require_write=False) == viewer
        with pytest.raises(PermissionError):
            adapter.authorize_record(record)
        adapter.members = {"someone_else"}
        with pytest.raises(PermissionError):
            adapter.authorize_record(record, require_write=False)
        record.service = "google"
        executor = SimpleNamespace(client=None)
        assert check_actor(executor, record, dashboard_read=True) == viewer
        for kwargs in ({}, {"write": True, "dashboard_read": True}):
            with pytest.raises(PermissionError):
                check_actor(executor, record, **kwargs)
        record.status = "running"
        with pytest.raises(PermissionError):
            check_actor(executor, record, dashboard_read=True)
    finally:
        CALLER.reset(ctx)
