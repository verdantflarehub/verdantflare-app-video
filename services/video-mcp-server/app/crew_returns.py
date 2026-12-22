"""Merge selected, version-matched specialist returns. No knowledge lookup or role selection."""
from .crew_shot import _check, _mapping, _same, _text
from .h3_shot import fields, load_document

# These are the pre-shoot destinations, not a catalog of all crew knowledge.
# Post, take and trial records deliberately have no destination here.
_FIELDS = {
    "storyboard": "id frames entry action exit first_frame keyframe",
    "camera": "camera", "movement": "camera", "acting": "performance",
    "lighting": "lighting", "sound": "sound", "dialogue": "delivery",
    "props": "props", "costume": "costume", "choreography": "dance",
    "directing": "preserve", "story": "intent cue", "screenwriting": "lines",
    "character": "director cast", "set": "director space", "style": "look",
    "shot": "references",
}
_NOTES = {"directing": "coverage", "story": "knowledge", "screenwriting": "script",
          "movement": "travel", "shot": "start_check preview missing"}
_SHOT = {"intent", "preserve", "first_frame", "cast", "director", "space", "look", "references"}


def _merge(base, changes, prefix, written, paths, path):
    """A return can update its own leaf, never another return or a locked reference."""
    _check(isinstance(base, dict), path)
    for key, value in _mapping(changes, path).items():
        dest = (*prefix, key)
        if isinstance(value, dict):
            _merge(base.setdefault(key, {}), value, dest, written, paths, path)
            continue
        _check(dest not in written, path + ".duplicate")
        if key in base and key in ("id", "ref", "subject", "environment", "images", "version"):
            _same(value, base[key], path + ".locked")
        written.add(dest)
        paths.append(".".join(dest))
        base[key] = value


def resolve(raw):
    doc = load_document(raw)
    meta = {"applied": [], "review_only": [], "blockers": []}
    if not isinstance(doc, dict) or "returns" not in doc:
        return doc, meta
    fields(doc, "crew", "draft returns")
    draft = _mapping(doc["draft"], "crew.draft")
    director = _mapping(draft.get("director"), "crew.director")
    beats = director.get("beats")
    _check(isinstance(beats, list) and all(isinstance(b, dict) and isinstance(b.get("id"), str)
                                          for b in beats), "crew.director.beats")
    by_id = {b["id"]: b for b in beats}
    _check(len(by_id) == len(beats), "crew.director.beats")
    returns = doc["returns"]
    _check(isinstance(returns, list) and returns, "crew.returns")
    written = set()
    for i, item in enumerate(returns):
        p = f"crew.returns[{i}]"
        fields(item, p, "role content")
        role, data = _text(item["role"], p + ".role"), item["content"]
        _check(role in _FIELDS, p + ".role")
        allowed = _FIELDS[role] + (" note" if role in _NOTES else "")
        _check(isinstance(data, dict) and len(data) > 1
               and set(data) <= {"target", *allowed.split()}, p + ".owner")
        target = data.get("target")
        fields(target, p, "shot_id revision beat_id")
        for key in ("shot_id", "revision"):
            _check(target[key] == draft.get(key), p + ".target." + key)
        bid = _text(target["beat_id"], p + ".target.beat_id")
        _check(bid in by_id, p + ".target.beat_id")
        beat = by_id[bid]
        root, local, paths = {}, {}, []
        for name, value in data.items():
            if name == "target":
                continue
            if name == "note":
                fields(value, p + ".note", "", _NOTES[role])
                _check(value, p + ".note")
                meta["review_only"].extend(f"{bid}.{role}.note.{k}" for k in value)
                if "missing" in value:
                    _check(isinstance(value["missing"], list), p + ".note.missing")
                    if value["missing"]:
                        meta["blockers"].append("unresolved_shot_inputs")
                continue
            if name == "camera":
                allowed_camera = {"movement"} if role == "movement" else {"framing", "angle"}
                _check(isinstance(value, dict) and set(value) <= allowed_camera, p + ".camera")
            if name == "director":
                fields(value, p, "subject" if role == "character" else "environment")
            if name == "first_frame":
                # A returned still may signal pending review, never grant a new approval.
                prior = draft.get(name)
                if isinstance(value, dict) and value.get("approval") == "approved":
                    _same(value, prior, p + ".first_frame")
            if name in ("costume", "props"):
                for who, desc in _mapping(value, p).items():
                    state = _mapping(desc, p).copy()
                    if "ref" in state:
                        root.setdefault(name, {})[who] = {"ref": state.pop("ref")}
                    if state:
                        local.setdefault(name, {})[who] = state
            else:
                (root if name in _SHOT else local)[name] = value
        if root:
            _merge(draft, root, (), written, paths, p)
        if local:
            _merge(beat, local, ("director", "beats", bid), written, paths, p)
        if paths:
            meta["applied"].append({"role": role, "beat_id": bid, "fields": paths})
    return draft, meta
