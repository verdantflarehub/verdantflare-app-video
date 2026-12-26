"""Pure, offline Shot.yaml -> video.generate parameters. No network or GPU access."""
import hashlib
import json
import re
from fractions import Fraction

import yaml

from .imports import UUID7


class ShotDumper(yaml.SafeDumper):
    """Display frame-aligned intervals and dimensions as compact numeric pairs."""

    def increase_indent(self, flow=False, indentless=False):
        return super().increase_indent(flow, False)

    def represent_sequence(self, tag, sequence, flow_style=None):
        pair = len(sequence) == 2 and all(type(n) in (int, float) for n in sequence)
        return super().represent_sequence(tag, sequence, flow_style=pair)


class ShotLoader(yaml.SafeLoader):
    depth = 0

    def compose_node(self, parent, index):
        if self.check_event(yaml.AliasEvent) or self.depth > 16:
            raise ValueError("shot: aliases or deep nesting")
        self.depth += 1
        try:
            return super().compose_node(parent, index)
        finally:
            self.depth -= 1

    def construct_mapping(self, node, deep=False):
        result = {}
        for k, v in node.value:
            key = self.construct_object(k)
            if not isinstance(key, str) or key in result:
                raise ValueError(f"line {k.start_mark.line + 1}: duplicate or invalid key {key}")
            result[key] = self.construct_object(v)
        return result


def fields(obj, path, required, optional=""):
    if not isinstance(obj, dict):
        raise ValueError(path)
    for key in required.split():
        if key not in obj:
            raise ValueError(f"{path}.{key}: missing")
    for key in obj:
        if key not in required.split() + optional.split():
            raise ValueError(f"{path}.{key}: unknown")


def string(value, path):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(path)
    return value.strip()


def frame(t, path):
    if type(t) not in (int, float) or not 0 <= t <= 15:
        raise ValueError(path)
    value = Fraction(str(t)) * 24
    if value.denominator != 1:
        # 1/24 s has no finite decimal representation. Accept its exact
        # round-trip float, never round arbitrary sub-frame timings.
        tick = round(value)
        if t == tick / 24:
            return tick
        raise ValueError(f"{path}: off frame grid")
    return int(value)


def load_document(source):
    if not isinstance(source, str) or len(source.encode()) > 65536:
        raise ValueError("shot: maximum 64 KiB")
    try:
        return yaml.load(source, Loader=ShotLoader)
    except yaml.YAMLError as exc:
        raise ValueError("shot: invalid YAML") from exc


def _digest(source, payload):
    return hashlib.sha256(json.dumps([source, payload], ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def fixed_image(value):
    return isinstance(value, str) and value.startswith("vfa1_") and UUID7.fullmatch(value[5:]) is not None


def compile_shot(source: str, bindings: dict[str, str] | None = None, crew_yaml: str | None = None):
    if bindings is not None and not isinstance(bindings, dict):
        raise ValueError("bindings")
    if any(not fixed_image(value) for value in (bindings or {}).values()):
        raise ValueError("invalid_reference")
    shot = load_document(source)
    extra = {}
    if crew_yaml is not None:
        from .crew_shot import assemble
        from .crew_returns import resolve
        draft, returns = resolve(crew_yaml)
        shot, handoff = assemble(draft, shot)
        for key, values in returns.items():
            if values:
                handoff.setdefault(key, []).extend(values)
        rendered = yaml.dump(shot, Dumper=ShotDumper, allow_unicode=True, sort_keys=False, width=65536)
        if len(rendered.encode()) > 65536:
            raise ValueError("shot: maximum 64 KiB")
        extra = {"assembled_shot_yaml": rendered, "handoff": handoff}
        source = ["vf.shot.draft/1", crew_yaml, rendered]
    fields(shot, "shot", "shot_id generation references director")
    sid = string(shot["shot_id"], "shot_id")
    g, refs, d = shot["generation"], shot["references"], shot["director"]
    fields(g, "generation", "model mode size duration fps seed steps",
           "second_pass long_video continue_from keep_for_continuation")
    fields(d, "director", "subject environment continuous_shot scene beats", "sound guides")
    fields(refs, "references", "images", "videos audios")
    if "guides" in d and (g.get("continue_from") or g.get("long_video")):
        raise ValueError("director.guides conflicts with generation.continue_from/long_video")
    for key in ("continue_from", "long_video", "keep_for_continuation"):
        if key in g:
            raise ValueError(f"generation.{key}: continuation not enabled")
    for key, val in (("model", "FastH3 Omni"), ("mode", "ref2va"), ("fps", 24), ("steps", 8)):
        if type(g[key]) is not type(val) or g[key] != val:
            raise ValueError("generation." + key)
    if type(g["duration"]) is not int or not 4 <= g["duration"] <= 15:
        raise ValueError("generation.duration")
    if type(g["seed"]) is not int or not 0 <= g["seed"] <= 0xffffffff:
        raise ValueError("generation.seed")
    sizes = {(1344, 768): "16:9", (768, 1344): "9:16", (768, 768): "1:1",
             (1024, 768): "4:3", (768, 1024): "3:4"}
    if not isinstance(g["size"], list) or any(type(x) is not int for x in g["size"]) or tuple(g["size"]) not in sizes:
        raise ValueError("generation.size")
    if d["continuous_shot"] is not True:
        raise ValueError("director.continuous_shot")
    if refs.get("videos", []) != [] or refs.get("audios", []) != []:
        raise ValueError("references: only images supported by Shot v1")
    if not isinstance(refs["images"], list) or not 2 <= len(refs["images"]) <= 9:
        raise ValueError("references.images")
    index, images, missing = {}, [], []
    definitions = []
    for i, item in enumerate(refs["images"]):
        path = f"references.images[{i}]"
        fields(item, path, "id role asset")
        ident = string(item["id"], path + ".id")
        asset = string(item["asset"], path + ".asset")
        if ident in index or item["role"] not in ("identity", "environment", "guide"):
            raise ValueError(path)
        index[ident] = i
        if fixed_image(asset):
            if asset in (bindings or {}):
                raise ValueError("invalid_reference")
            artifact = asset
        else:
            if (asset.startswith("vfa1_") or re.fullmatch(r"(art|imp)_[0-9a-f]{32}", asset) or UUID7.fullmatch(asset)
                    or any(c in asset for c in ("/", "\\", ":"))):
                raise ValueError("invalid_reference")
            artifact = (bindings or {}).get(asset)
        if artifact is None:
            missing.append(asset)
            images.append({"asset": asset, "purpose": item["role"]})
        else:
            images.append({"artifact_id": artifact, "purpose": item["role"]})
        definitions.append(f"<Picture {i+1}> = {ident} ({item['role']})")
    for key, role in (("subject", "identity"), ("environment", "environment")):
        ident = string(d[key], "director." + key)
        if ident not in index or images[index[ident]]["purpose"] != role:
            raise ValueError("director." + key)
    second = g.get("second_pass")
    postprocess = None
    if isinstance(second, dict) and second.get("model") == "Regenerate-2K":
        from .regenerate import resolve_2k_target_geometry
        fields(second, "generation.second_pass", "model enabled", "size")
        if type(second["enabled"]) is not bool:
            raise ValueError("generation.second_pass.enabled")
        grid = "budget_1440p"
        geometry = resolve_2k_target_geometry(*g["size"], grid)
        target = [geometry["target_w"], geometry["target_h"]]
        if "size" in second and (second["size"] != target or any(type(n) is not int for n in second["size"])):
            raise ValueError(f"generation.second_pass.size: expected {target}")
        if second["enabled"]:
            postprocess = {"regenerate_2k": {"profile": "open_h3_2k_ic", "grid_mode": grid}}
        second = None
    elif "second_pass" in g:
        fields(g["second_pass"], "generation.second_pass", "mode target")
        if g["second_pass"] != {"mode": "face_repair_if_needed", "target": d["subject"]}:
            raise ValueError("generation.second_pass")
    guides = []
    if "guides" in d:
        if not isinstance(d["guides"], list) or not 1 <= len(d["guides"]) <= 8:
            raise ValueError("director.guides")
        for n, item in enumerate(d["guides"]):
            path = f"director.guides[{n}]"
            fields(item, path, "time_s image_id")
            pos = frame(item["time_s"], path + ".time_s")
            idx = index.get(string(item["image_id"], path + ".image_id"))
            if idx is None or images[idx]["purpose"] != "guide":
                raise ValueError(path + ".image_id")
            if pos >= g["duration"] * 24 or (guides and pos <= guides[-1]["frame_index"]):
                raise ValueError(path + ".time_s")
            guides.append({"image_index": idx, "frame_index": pos})
    if not isinstance(d["beats"], list) or not d["beats"]:
        raise ValueError("director.beats")
    starts, lines, sounds = [], [], []
    if "sound" in d:
        sounds.append(string(d["sound"], "director.sound"))
    end = 0
    for i, beat in enumerate(d["beats"]):
        path = f"director.beats[{i}]"
        fields(beat, path, "time action camera", "expression dialogue lighting sound transition keyframe")
        fields(beat["camera"], path + ".camera", "framing angle movement")
        if not isinstance(beat["time"], list) or len(beat["time"]) != 2:
            raise ValueError(path + ".time")
        left, right = beat["time"]
        start, stop = [frame(t, path + ".time") for t in (left, right)]
        if start != end or stop <= start:
            raise ValueError(path + ".time")
        if "keyframe" in beat:
            if "guides" in d:
                raise ValueError(f"{path}.keyframe conflicts with director.guides")
            idx = index.get(string(beat["keyframe"], path + ".keyframe"))
            if idx is None or images[idx]["purpose"] != "guide":
                raise ValueError(path + ".keyframe: expected a guide image ID")
            if len(guides) >= 8:
                raise ValueError(path + ".keyframe: maximum 8 guides")
            guides.append({"image_index": idx, "frame_index": start})
        starts.append(start)
        end = stop
        stamp = f"{left}–{right}s"
        parts = [string(beat["action"], path + ".action")]
        parts.extend(string(beat["camera"][k], path + ".camera." + k) for k in ("framing", "angle", "movement"))
        for key in ("expression", "lighting", "transition", "dialogue", "sound"):
            if key in beat:
                value = string(beat[key], path + "." + key)
                if key == "sound":
                    sounds.append(f"{stamp} {value}")
                else:
                    parts.append(f"<d>{value}</d>" if key == "dialogue" else value)
        lines.append(stamp + " " + "，".join(parts))
    if {i for i, x in enumerate(images) if x["purpose"] == "guide"} != {x["image_index"] for x in guides}:
        raise ValueError("director.guides: unused guide")
    if end != g["duration"] * 24:
        raise ValueError("director.beats: duration mismatch")
    sections = {
        "subject_definitions": "\n".join(definitions),
        "summary": string(d["scene"], "director.scene"),
        "retention_analysis": f"保持 {d['subject']} 身份和 {d['environment']} 空间关系。",
        "detailed_description": "[Shot 1] 一镜到底。\n" + "\n".join(lines),
        "overall_soundscape": "\n".join(sounds) or "自然环境声",
        "non_diegetic_music": "none",
    }
    payload = dict(model="minimax-h3-ref2va", route="h3-fasth3", seed=g["seed"],
                   duration_seconds=g["duration"], aspect_ratio=sizes[tuple(g["size"])],
                   references={"images": images}, quality_profile="fasth3-nvfp4",
                   prompt="\n\n".join(f"{k}:\n{v}" for k, v in sections.items()))
    if guides:
        payload["image_guides"] = guides
    if postprocess:
        payload["postprocess"] = postprocess
    if crew_yaml is not None:
        if len(payload["prompt"].encode()) > 4096 or g["seed"] > 0x7fffffff:
            raise ValueError("shot_operator_limits")
    digest = _digest(source, payload)
    uploads = {}
    timeline = []
    for guide in guides:
        i = guide["image_index"]
        timeline.append({"frame_index": guide["frame_index"], "upload_index": uploads.setdefault(i, len(uploads))})
    return {**extra, "shot_id": sid, "guide_uploads": timeline, "digest": digest, "unbound_assets": missing, "beat_frames": starts,
            "request": payload, "deferred_second_pass": second,
            **({"second_pass_size": target} if postprocess else {})}
