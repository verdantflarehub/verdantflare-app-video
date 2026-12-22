"""Project the selected, versioned crew draft into one FastH3 shot, without inference."""
from __future__ import annotations

import re

from .h3_shot import fields, string


class ShotMismatch(ValueError):
    """A controlled diagnostic. Never include the supplied prose or an arbitrary key."""


def _check(test, path):
    if not test:
        raise ShotMismatch(path)


def _text(value, path):
    s = string(value, path)
    _check(s == value and not any(c in s for c in ("\r", "\n", "<d>", "</d>")), path)
    return s


def _list(value, path):
    _check(isinstance(value, list) and value, path)
    return value


def _mapping(value, path):
    _check(isinstance(value, dict) and value, path)
    return value


def _words(record, keys, path, required=""):
    fields(record, path, required, keys)
    return [_text(record[k], path + "." + k) for k in keys.split() if k in record]


def _join(parts):
    # Don't deduplicate by substring: the same gesture can recur at different beats.
    out = ""
    for part in parts:
        if part:
            out += ("" if not out or out.endswith(("。", "！", "？")) else "。") + part
    return out


def _seconds(frame):
    return frame // 24 if frame % 24 == 0 else frame / 24


def _time(span, bounds, path):
    _check(isinstance(span, list) and len(span) == 2 and all(type(t) is int for t in span)
           and bounds[0] <= span[0] < span[1] <= bounds[1], path)
    return list(map(_seconds, span))


def _when(span, bounds, path):
    start, end = _time(span, bounds, path)
    if span == bounds:
        return ""
    if any(i % 3 for i in span):
        return f"从第{span[0]}帧起至第{span[1]}帧前，"
    return f"第{start}至{end}秒，"


def _dance(dance, beat, actors, path):
    fields(dance, path, "performers events", "formation support accent handoff")
    cast = _list(dance["performers"], path)
    _check(all(isinstance(k, str) and k in actors for k in cast) and len(set(cast)) == len(cast), path)
    parts = [_text(dance[k], path) for k in ("formation", "support", "accent") if k in dance]
    for event in _list(dance["events"], path):
        fields(event, path, "performer frames action")
        who = event["performer"]
        _check(who in cast, path)
        cue = _when(event["frames"], beat["frames"], path)
        parts.append(cue + actors[who] + _text(event["action"], path))
    if "handoff" in dance:
        parts.append(_text(dance["handoff"], path))
    return parts


def _beat(b, path, bounds, actors, draft, review):
    fields(b, path, "id frames action camera",
           "entry cue exit keyframe performance props costume lighting dance lines delivery sound transition")
    camera = b["camera"]
    _words(camera, "framing angle movement", path + ".camera", "framing angle movement")
    result = {"time": _time(b["frames"], bounds, path + ".frames")}
    starts, contacts, finishes, expressions, sounds = [], [], [], [], []
    for key in ("props", "costume"):
        if key not in b:
            continue
        event = "contact" if key == "props" else "change"
        for who, record in _mapping(b[key], path + "." + key).items():
            _check(who in draft.get(key, {}), path + "." + key)
            _check(_words(record, "entry " + event + " exit", path + "." + key), path + "." + key)
            for target, name in ((starts, "entry"), (contacts, event), (finishes, "exit")):
                if name in record:
                    prefix = actors[who] if key == "costume" else ""
                    target.append(prefix + record[name])

    actions = []
    if "performance" in b:
        for who, record in _mapping(b["performance"], path + ".performance").items():
            at = path + ".performance"
            _check(who in actors, at)
            fields(record, at, "", "emotion felt shown cue frames start action expression end")
            _check("action" in record or "expression" in record, at)
            for key in ("emotion", "felt", "shown"):
                if key in record:
                    _text(record[key], at + "." + key)
                    review.append(f"{b['id']}.performance.{who}.{key}")
            phrase = _when(record.get("frames", b["frames"]), b["frames"], at + ".frames") + actors[who]
            moves = [_text(record[k], at + "." + k) for k in ("start", "cue", "action", "end") if k in record]
            if moves:
                actions.append(phrase + "，".join(moves))
            if "expression" in record:
                expressions.append(phrase + _text(record["expression"], at + ".expression"))
    if "dance" in b:
        actions.extend(_dance(b["dance"], b, actors, path + ".dance"))
    intro = [_text(b[k], path + "." + k) for k in ("entry", "cue") if k in b]
    if "exit" in b:
        finishes.append(_text(b["exit"], path + ".exit"))
    result["action"] = _join(intro + starts + [_text(b["action"], path + ".action")] +
                             contacts + actions + finishes)
    result["camera"] = camera
    for key in ("keyframe", "transition"):
        if key in b:
            result[key] = _text(b[key], path + "." + key)
    if expressions:
        result["expression"] = _join(expressions)
    if "lighting" in b:
        lights = _words(b["lighting"], "source direction change", path + ".lighting")
        _check(lights, path + ".lighting")
        result["lighting"] = "，".join(lights)
    if "sound" in b:
        for sound in _list(b["sound"], path + ".sound"):
            sounds.append("，".join(_words(sound, "sync source event", path + ".sound", "event")))
    if "lines" in b or "delivery" in b:
        lines = _list(b.get("lines"), path + ".lines")
        _check(len(lines) == 1, path + ".lines")
        line = lines[0]
        fields(line, path + ".lines", "id speaker text")
        ident = _text(line["id"], path + ".lines.id")
        result["dialogue"] = _text(line["text"], path + ".lines.text")
        speaker = _text(line["speaker"], path + ".lines.speaker")
        if speaker in actors:
            images = draft["references"]["images"]
            index = next(i for i, ref in enumerate(images, 1) if ref["id"] == speaker)
            speaker = f"<Picture {index}>"
        sounds.append(speaker + "说话")
        if "delivery" in b:
            item = b["delivery"]
            _check(isinstance(item, dict) and list(item) == [ident], path + ".delivery")
            detail = item[ident]
            _check(_words(detail, "position listener stress pause", path + ".delivery"), path + ".delivery")
            if "position" in detail:
                sounds.append("声源在" + detail["position"])
            if "listener" in detail:
                sounds.append("听者为" + detail["listener"])
            if "stress" in detail:
                stress = detail["stress"]
                sounds.append(f"重读“{stress}”" if stress in result["dialogue"] else stress)
            if "pause" in detail:
                sounds.append(detail["pause"])
    if sounds:
        result["sound"] = _join(sounds)
    return result


def _same(candidate, expected, path="shot"):
    """Compare the entire proposed channel, preserving list order and scalar types."""
    _check(type(candidate) is type(expected), path)
    if isinstance(expected, dict):
        _check(candidate.keys() == expected.keys(), path)
        for key, v in expected.items():
            _same(candidate[key], v, path + "." + key)
    elif isinstance(expected, list):
        _check(len(candidate) == len(expected), path)
        for i, v in enumerate(expected):
            _same(candidate[i], v, f"{path}[{i}]")
    else:
        _check(candidate == expected, path)


def assemble(draft, channel):
    fields(draft, "crew", "schema_version shot_id revision clock references director",
           "intent preserve first_frame cast space look props costume")
    _check(draft["schema_version"] == "vf.shot.draft/1", "crew.schema_version")
    _check(isinstance(channel, dict) and "generation" in channel, "shot.generation")
    revision = _text(draft["revision"], "crew.revision")
    g = channel["generation"]
    _check(isinstance(g, dict) and type(g.get("duration")) is int, "shot.generation.duration")
    _check(4 <= g["duration"] <= 15, "shot.generation.duration")
    total = g["duration"] * 24
    _same(draft["clock"], {"fps_num": 24, "fps_den": 1, "frames": total}, "crew.clock")
    d = draft["director"]
    fields(d, "crew.director", "scene subject environment continuous_shot beats", "sound guides")
    refs = draft["references"]
    fields(refs, "crew.references", "images")
    images = _list(refs["images"], "crew.references.images")
    identity = {}
    for i, row in enumerate(images):
        fields(row, "crew.image", "id role asset")
        for name in row:
            _text(row[name], "crew.image." + name)
        _check(re.fullmatch(r"[A-Za-z0-9_-]{1,64}", row["id"]), "crew.image.id")
        if row["role"] == "identity":
            identity[row["id"]] = (i + 1, row["asset"])
    actors = {k: (f"<Picture {n}> " if len(identity) > 1 else "") for k, (n, _) in identity.items()}
    start = draft.get("first_frame")
    blockers, review = [], []
    if "intent" in draft:
        _text(draft["intent"], "crew.intent")
        review.append("intent")
    if "first_frame" in draft:
        fields(start, "crew.first_frame", "role approval", "image_id version")
        _check(start["role"] == "start", "crew.first_frame.role")
        _text(start["approval"], "crew.first_frame.approval")
        if "version" in start:
            _text(start["version"], "crew.first_frame.version")
        if "image_id" in start:
            _text(start["image_id"], "crew.first_frame.image_id")
        if start["approval"] != "approved":
            blockers.append("first_frame_not_approved")
        review.append("first_frame")
    for key in ("props", "costume", "cast"):
        if key in draft:
            for who, item in _mapping(draft[key], "crew." + key).items():
                _check(re.fullmatch(r"[A-Za-z0-9_-]{1,64}", who) and (key == "props" or who in actors), "crew." + key)
                fields(item, "crew." + key, "ref", "views anchors" if key == "cast" else "")
                ref = _text(item["ref"], "crew." + key + ".ref")
                if key == "cast":
                    _check(ref == identity[who][1], "crew.cast.ref")
                    for k in ("views", "anchors"):
                        if k in item:
                            for hint in _list(item[k], "crew.cast." + k):
                                _text(hint, "crew.cast." + k)
                review.append(key + "." + who)
    target = {k: d[k] for k in ("subject", "environment", "continuous_shot", "guides") if k in d}
    scene = [_text(d["scene"], "crew.director.scene")]
    for key, keys in (("space", "layout path reveal"), ("look", "palette contrast surface")):
        if key in draft:
            scene.extend(_words(_mapping(draft[key], key), keys, key))
    if "preserve" in draft:
        scene.extend(_text(t, "crew.preserve") for t in _list(draft["preserve"], "crew.preserve"))
    target["scene"] = _join(scene)
    if "sound" in d:
        target["sound"] = _text(d["sound"], "crew.director.sound")
    beats, ids, cursor = [], [], 0
    for i, b in enumerate(_list(d["beats"], "crew.director.beats")):
        path = f"crew.director.beats[{i}]"
        _check(isinstance(b, dict) and isinstance(b.get("id"), str) and
               re.fullmatch(r"[A-Za-z0-9_-]{1,64}", b["id"]) and b["id"] not in ids, path + ".id")
        ids.append(b["id"])
        item = _beat(b, path, [0, total], actors, draft, review)
        _check(b["frames"][0] == cursor, path + ".frames")
        cursor = b["frames"][1]
        beats.append(item)
    _check(cursor == total, "crew.clock.frames")
    if "无对白" in draft.get("preserve", []):
        _check(all("dialogue" not in b for b in beats), "crew.preserve")
    target["beats"] = beats
    if start is not None:
        first = beats[0].get("keyframe")
        if "guides" in d and isinstance(d["guides"], list) and d["guides"]:
            point = d["guides"][0]
            if isinstance(point, dict) and point.get("time_s") == 0:
                first = point.get("image_id")
        if not first or start.get("image_id") != first:
            blockers.append("first_frame_guide_missing")
    out = {"shot_id": _text(draft["shot_id"], "crew.shot_id"), "generation": g,
           "references": refs, "director": target}
    if set(channel) != {"generation"}:
        _same(channel, out)
    return out, {"revision": revision, "beat_ids": ids, "review_only": review, "blockers": blockers}
