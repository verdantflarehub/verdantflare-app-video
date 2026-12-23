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
    records = [SimpleNamespace(project_id=key, service="local", authority=authority)
               for key, authority in [("team", actor), ("team", dict(actor, user_id="peer")),
                                      ("team", dict(actor, organization_id="other")), ("denied", actor)]]
    token = CALLER.set(actor)
    try:
        assert Dashboard._filter_authorized_records(dash, records) == records[:2]
    finally:
        CALLER.reset(token)
