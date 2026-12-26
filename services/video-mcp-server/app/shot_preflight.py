"""Read the original handoff separately from the compiler. No model, I/O or inference."""

from .crew_shot import _check, _same
from .h3_shot import _digest, load_document


def _contains(target, values, path):
    for value in values:
        _check(value in target, path)


def _crew_beats(draft, shot, handoff):
    """Use only the selected beat for evidence, never a document-wide text match."""
    src, dst = draft["director"], shot["director"]
    _same(shot["shot_id"], draft["shot_id"], "shot.shot_id")
    _same(shot["references"], draft["references"], "shot.references")
    _same(handoff["revision"], draft["revision"], "handoff.revision")
    _same(handoff["beat_ids"], [b["id"] for b in src["beats"]], "handoff.beat_ids")
    for key in ("subject", "environment", "continuous_shot", "sound", "guides"):
        _same(dst.get(key), src.get(key), "shot.director." + key)
    _contains(dst["scene"], [src["scene"], *draft.get("preserve", []),
                            *draft.get("space", {}).values(), *draft.get("look", {}).values()], "shot.director.scene")
    _check(len(src["beats"]) == len(dst["beats"]), "shot.director.beats")
    people = {r["id"]: i + 1 for i, r in enumerate(draft["references"]["images"]) if r["role"] == "identity"}
    for i, (original, beat) in enumerate(zip(src["beats"], dst["beats"])):
        path = f"shot.director.beats[{i}]."
        _check(beat["time"] == [n / 24 for n in original["frames"]], path + "time")
        for key in ("keyframe", "camera", "transition"):
            _same(beat.get(key), original.get(key), path + key)
        actions = [original[k] for k in ("entry", "cue", "action", "exit") if k in original]
        for key in ("costume", "props"):
            for obj in original.get(key, {}).values():
                actions.extend(obj.values())
        def actor_at(person, event):
            a, z = event.get("frames", original["frames"])
            clock = ""
            if [a, z] != original["frames"]:
                if a % 3 or z % 3:
                    clock = f"从第{a}帧起至第{z}帧前，"
                else:
                    clock = f"第{a/24:g}至{z/24:g}秒，"
            return clock + (f"<Picture {people[person]}> " if len(people) > 1 else "")

        for person, perf in original.get("performance", {}).items():
            actor = actor_at(person, perf)
            moves = [perf[k] for k in ("start", "cue", "action", "end") if k in perf]
            if moves:
                actions.append(actor + "，".join(moves))
            if "expression" in perf:
                _check(actor + perf["expression"] in beat.get("expression", ""), path + "expression")
        dance = original.get("dance", {})
        actions.extend(dance[k] for k in ("formation", "support", "accent", "handoff") if k in dance)
        actions.extend(actor_at(evt["performer"], evt) + evt["action"] for evt in dance.get("events", []))
        _contains(beat["action"], actions, path + "action")
        _contains(beat.get("lighting", ""), original.get("lighting", {}).values(), path + "lighting")
        sounds = [v for item in original.get("sound", []) for v in item.values()]
        if "lines" in original:
            line = original["lines"][0]
            _same(beat.get("dialogue"), line["text"], path + "dialogue")
            who = line["speaker"]
            sounds.append(f"<Picture {people[who]}>" if who in people else who)
            sounds.extend(original.get("delivery", {}).get(line["id"], {}).values())
        else:
            _check("dialogue" not in beat, path + "dialogue")
        _contains(beat.get("sound", ""), sounds, path + "sound")
    if "first_frame" in draft and not handoff["blockers"]:
        first = draft["first_frame"]
        anchor = dst["beats"][0].get("keyframe")
        if "guides" in dst and dst["guides"][0]["time_s"] == 0:
            anchor = dst["guides"][0]["image_id"]
        _check(first["approval"] == "approved" and anchor and first.get("image_id") == anchor, "crew.first_frame")


def _request(shot, bindings, plan):
    """Verify actual model field placement and the zero-based upload schedule."""
    req, d = plan["request"], shot["director"]
    images = shot["references"]["images"]
    index, expected, subjects = {}, [], []
    for i, ref in enumerate(images):
        name, asset = ref["id"].strip(), ref["asset"].strip()
        index[name] = i
        if asset in bindings or asset.startswith("vfa1_"):
            expected.append({"artifact_id": bindings.get(asset, asset), "purpose": ref["role"]})
        else:
            expected.append({"asset": asset, "purpose": ref["role"]})
        subjects.append(f"<Picture {i + 1}> = {name} ({ref['role']})")
    _same(req.get("references"), {"images": expected}, "request.references")
    events = [(p["time_s"], p["image_id"]) for p in d.get("guides", [])]
    vision = ["[Shot 1] 一镜到底。"]
    audio = [d["sound"].strip()] if "sound" in d else []
    starts = []
    for beat in d["beats"]:
        left, right = beat["time"]
        starts.append(round(left * 24))
        if "keyframe" in beat:
            events.append((left, beat["keyframe"]))
        label = f"{left}–{right}s "
        parts = [beat["action"], *[beat["camera"][k] for k in ("framing", "angle", "movement")]]
        parts.extend(beat[k] for k in ("expression", "lighting", "transition") if k in beat)
        if "dialogue" in beat:
            parts.append("<d>" + beat["dialogue"].strip() + "</d>")
        vision.append(label + "，".join(v.strip() for v in parts))
        if "sound" in beat:
            audio.append(label + beat["sound"].strip())
    _same(plan["beat_frames"], starts, "beat_frames")
    guides, uploads, positions = [], [], {}
    for time, name in events:
        frame, number = round(time * 24), index[name.strip()]
        guides.append({"image_index": number, "frame_index": frame})
        uploads.append({"frame_index": frame, "upload_index": positions.setdefault(number, len(positions))})
    _same(req.get("image_guides", []), guides, "request.image_guides")
    _same(plan["guide_uploads"], uploads, "guide_uploads")
    _same(req.get("duration_seconds"), shot["generation"]["duration"], "request.duration_seconds")
    _same(req.get("seed"), shot["generation"]["seed"], "request.seed")
    _same(req.get("route"), "h3-fasth3", "request.route")
    _same(req.get("quality_profile"), "fasth3-nvfp4", "request.quality_profile")
    sizes = {"16:9": [1344, 768], "9:16": [768, 1344], "1:1": [768, 768],
             "4:3": [1024, 768], "3:4": [768, 1024]}
    _same(sizes.get(req.get("aspect_ratio")), shot["generation"]["size"], "request.aspect_ratio")
    expected_prompt = "\n\n".join([
        "subject_definitions:\n" + "\n".join(subjects),
        "summary:\n" + d["scene"].strip(),
        f"retention_analysis:\n保持 {d['subject']} 身份和 {d['environment']} 空间关系。",
        "detailed_description:\n" + "\n".join(vision),
        "overall_soundscape:\n" + ("\n".join(audio) or "自然环境声"),
        "non_diegetic_music:\nnone",
    ])
    _same(req.get("prompt"), expected_prompt, "request.prompt")


def verify_delivery(source, bindings, crew_yaml, plan):
    basis, shot = source, load_document(source)
    if crew_yaml is not None:
        rendered = plan["assembled_shot_yaml"]
        basis = ["vf.shot.draft/1", crew_yaml, rendered]
        channel = load_document(rendered)
        _same(channel["generation"], shot["generation"], "shot.generation")
        if set(shot) != {"generation"}:
            _same(channel, shot)
        from .crew_returns import resolve
        draft, returns = resolve(crew_yaml)
        _same(plan["handoff"].get("applied", []), returns["applied"], "handoff.applied")
        _contains(plan["handoff"]["blockers"], returns["blockers"], "handoff.blockers")
        _crew_beats(draft, channel, plan["handoff"])
        shot = channel
    _request(shot, bindings or {}, plan)
    _same(plan["digest"], _digest(basis, plan["request"]), "request.digest")


def delivery_digest(request):
    """Fingerprint just what must survive the FastH3 operator. This is not authorization."""
    import hashlib
    import json

    items = [
        "shot-v1", hashlib.sha256(request["prompt"].encode()).hexdigest(),
        request["duration_seconds"], request["seed"], request["aspect_ratio"],
        [ref["artifact_id"] for ref in request["references"]["images"]],
        request.get("image_guides", []),
    ]
    return hashlib.sha256(json.dumps(items, separators=(",", ":"), sort_keys=True).encode()).hexdigest()
