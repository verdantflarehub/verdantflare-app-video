from types import SimpleNamespace
from app.dashboard import Dashboard, CALLER


def test_my_works_before_totals():
    request = SimpleNamespace(headers={"X-VF-Personal-Project": "mine"})
    actor = {"organization_id": "org", "user_id": "me"}
    records = [SimpleNamespace(project_id=k, authority=a) for k, a in [
        ("mine", None), ("team", actor), ("team", None), ("team", dict(actor,user_id="peer")),
        ("team", dict(actor,organization_id="other"))]]
    token = CALLER.set(actor)
    try:
        assert Dashboard._my_records(request, records) == records[:2]
        assert Dashboard._my_records(request, records, "all") == records[:2]
        assert Dashboard._my_records(request, records, "team") == records[1:]
    finally:
        CALLER.reset(token)
