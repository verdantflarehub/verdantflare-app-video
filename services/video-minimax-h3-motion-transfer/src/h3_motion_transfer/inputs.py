"""Read and validate the project inputs again at the execution boundary."""
import hashlib
import json
from pathlib import Path
import re


def sha256(path: Path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def resolve_inputs(root: Path, request):
    inputs = {}
    project = request["project_id"]
    if not project:
        raise ValueError("missing project")
    roles = {"source_artifact_id": "video", "character_image_artifact_id": "image"}
    if "outfit_image_artifact_id" in request:
        roles["outfit_image_artifact_id"] = "image"
    if request["environment_mode"] == "reference_image":
        roles["environment_image_artifact_id"] = "image"
    elif request["environment_mode"] != "model_default" or "environment_image_artifact_id" in request:
        raise ValueError("invalid environment inputs")
    for field, kind in roles.items():
        artifact = request[field]
        if not re.fullmatch("art_[0-9a-f]{32}", artifact):
            raise ValueError("invalid artifact ID")
        directory = root / "artifacts" / artifact
        meta = directory / "metadata.json"
        if directory.is_symlink() or meta.is_symlink() or meta.stat().st_size > 65536:
            raise ValueError("invalid artifact metadata")
        record = json.loads(meta.read_bytes())
        if record["artifact_id"] != artifact or record["project_id"] != project:
            raise ValueError("artifact unavailable in project")
        path = directory / record["filename"]
        if path.parent != directory or path.is_symlink() or not path.is_file():
            raise ValueError("invalid artifact file")
        if not record["media_type"].startswith(kind + "/") or path.stat().st_size != record["size"]:
            raise ValueError("artifact type or size mismatch")
        digest = request["input_sha256"][field]
        if digest != record["sha256"] or sha256(path) != digest:
            raise ValueError("artifact digest mismatch")
        inputs[field] = path
    return inputs
