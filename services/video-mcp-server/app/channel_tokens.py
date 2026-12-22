"""Dynamic per-channel execution token lookup (Secret volume mount + env fallback)."""
from __future__ import annotations

import os
from pathlib import Path
import re

_CHANNEL_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")


def get_channel_token(channel_id: str, *, env=None) -> str:
    if not isinstance(channel_id, str) or not _CHANNEL_ID_RE.fullmatch(channel_id):
        return ""
    env = os.environ if env is None else env
    tokens_dir = Path(env.get("VIDEO_CHANNEL_TOKENS_DIR", "/etc/video-channel-tokens"))
    try:
        candidate = tokens_dir / channel_id
        if candidate.is_file():
            value = candidate.read_text(encoding="utf-8").strip()
            if len(value) >= 32:
                return value
    except OSError:
        pass
    norm = channel_id.upper().replace("-", "_").replace(".", "_")
    for suffix in ("_INTERNAL_TOKEN", "_EXECUTION_TOKEN", "_CHANNEL_TOKEN"):
        value = (env.get(norm + suffix) or "").strip()
        if len(value) >= 32:
            return value
    return ""
