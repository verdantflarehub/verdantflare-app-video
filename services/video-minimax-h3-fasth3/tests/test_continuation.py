import httpx
import pytest

from h3_fasth3 import continuation as chain
from h3_fasth3.errors import RuntimeErrorCode


@pytest.mark.parametrize("failure", ["", "missing", "wrong_id", "external"])
def test_lease_local_chain(tmp_path, monkeypatch, failure):
    image = tmp_path / "ref.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\nref")
    files = dict(images=[image], videos=[], audios=[])
    out = tmp_path / "chain"
    req = dict(prompt="rain", seconds=5, target=dict(aspect_ratio="16:9"))
    jobs = []

    def transport(r):
        if r.method == "POST":
            assert r.url.path == "/v1/videos"
            assert b"\r\n124\r\n" in r.content
            if jobs:
                assert f'"continue_from": "{jobs[-1]}"'.encode() in r.content
                assert b'"continue_overlap_frames": 22' in r.content
                if failure == "missing":
                    return httpx.Response(400)
            else:
                assert b"continue_from" not in r.content
            jobs.append(f"video_{len(jobs)}")
            return httpx.Response(200, json=dict(id=jobs[-1], status="queued"))
        if r.url.path.endswith("/content"):
            assert r.url.path == f"/v1/videos/{jobs[-1]}/content"
            return httpx.Response(200, content=b"video")
        assert r.url.path == f"/v1/videos/{jobs[-1]}"
        return httpx.Response(200, json=dict(id="wrong" if failure == "wrong_id" else jobs[-1], status="completed"))

    client = httpx.Client(transport=httpx.MockTransport(transport), base_url="http://localhost")
    monkeypatch.setattr(chain.omni, "service", lambda: client)
    monkeypatch.setattr(chain.time, "sleep", lambda _: None)
    monkeypatch.setattr(chain.omni, "output_info", lambda p, g, n: dict(frames=n))
    if failure == "external":
        with pytest.raises(RuntimeErrorCode, match="invalid_continuation_request"):
            chain.run_chain([req, dict(req, continue_from="outside")], files, out)
        assert not jobs and not out.exists()
        client.close()
    elif failure:
        with pytest.raises(RuntimeErrorCode, match="omni_http_400" if failure == "missing" else "omni_job_mismatch"):
            chain.run_chain([req, req], files, out)
        assert client.is_closed and len(jobs) == 1 and not (out / "1.mp4").exists()
        assert (out / "0.mp4").exists() == (failure == "missing")
    else:
        result = chain.run_chain([req] * 3, files, out)
        assert [r["media"]["frames"] for r in result] == [124, 119, 119]
        assert [r["continue_from"] for r in result] == [None, "video_0", "video_1"]
        assert client.is_closed


def test_join_with_real_media(tmp_path, monkeypatch):
    import shutil
    import subprocess
    if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
        pytest.skip("ffmpeg and ffprobe required")
    clips = []
    for n in (124, 119):
        file = tmp_path / f"{n}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=1344x768:r=24",
                        "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000",
                        "-t", str(n / 24), "-c:v", "libx264", "-preset", "ultrafast",
                        "-c:a", "aac", str(file)], check=True)
        clips.append(file.read_bytes())

    def transport(r):
        if r.method == "POST":
            if len(clips) == 1:
                assert b"walk" in r.content and b'"continue_from": "video_2"' in r.content
            return httpx.Response(200, json=dict(id=f"video_{len(clips)}", status="completed"))
        return httpx.Response(200, content=clips.pop(0))

    client = httpx.Client(transport=httpx.MockTransport(transport), base_url="http://localhost")
    monkeypatch.setattr(chain.omni, "service", lambda: client)
    image = tmp_path / "ref.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\nref")
    result = chain.run(dict(prompt="rain", seconds=10, continuation_prompt="walk",
                            target=dict(aspect_ratio="16:9")), dict(images=[image], videos=[], audios=[]),
                       tmp_path / "output.mp4", lambda _: None)
    assert result["media"]["frames"] == 243
    assert client.is_closed and not clips
