"""Jimeng (Dreamina Canvas CLI) video channel adapter for Video MCP."""
from __future__ import annotations

import os
from typing import Any
from urllib.parse import urlsplit

import httpx

MODELS: dict[str, tuple[int, int]] = {
    "seedance_2_6": (4, 30),
    "seedance_2_6_flash": (4, 30),
    "happy_wan": (4, 45),
    "kling_4_5_preview": (4, 45),
    "kling_4_5_preview_draft": (4, 45),
    "kling_4_5_preview_promote": (4, 45),
}

RESOLUTIONS: dict[str, tuple[str, ...]] = {
    "seedance_2_6": ("720p", "1080p", "4k"),
    "seedance_2_6_flash": ("720p", "1080p"),
    "happy_wan": ("480p", "720p", "1080p"),
    "kling_4_5_preview": ("1080p",),
    "kling_4_5_preview_draft": ("480p",),
    "kling_4_5_preview_promote": ("1080p",),
}

DEFAULT_RESOLUTIONS: dict[str, str] = {
    "seedance_2_6": "1080p",
    "seedance_2_6_flash": "720p",
    "happy_wan": "1080p",
    "kling_4_5_preview": "1080p",
    "kling_4_5_preview_draft": "480p",
    "kling_4_5_preview_promote": "1080p",
}

RATIOS = ("16:9", "9:16", "4:3", "3:4", "1:1", "21:9")

REF_LIMITS: dict[str, dict[str, int]] = {
    "seedance_2_6": {"images": 30, "videos": 10, "audios": 10, "total": 50},
    "seedance_2_6_flash": {"images": 30, "videos": 10, "audios": 10, "total": 50},
    "happy_wan": {"images": 50, "videos": 10, "audios": 10, "total": 70},
    "kling_4_5_preview": {"images": 2, "videos": 0, "audios": 0, "total": 2},
    "kling_4_5_preview_draft": {"images": 2, "videos": 0, "audios": 0, "total": 2},
    "kling_4_5_preview_promote": {"images": 0, "videos": 0, "audios": 0, "total": 0},
}

MODES: dict[str, tuple[str, ...]] = {
    "seedance_2_6": ("text_to_video", "image_to_video", "first_last_frame_to_video", "reference_to_video"),
    "seedance_2_6_flash": ("text_to_video", "image_to_video", "first_last_frame_to_video", "reference_to_video"),
    "happy_wan": ("text_to_video", "image_to_video", "first_last_frame_to_video", "reference_to_video"),
    "kling_4_5_preview": ("text_to_video", "image_to_video", "first_last_frame_to_video"),
    "kling_4_5_preview_draft": ("text_to_video", "image_to_video", "first_last_frame_to_video"),
    "kling_4_5_preview_promote": ("sample_promote",),
}


def limits(model: str) -> dict[str, int]:
    return dict(REF_LIMITS.get(model, {"images": 0, "videos": 0, "audios": 0, "total": 0}))


class JimengAdapter:
    route = "jimeng"

    def __init__(self, executor=None, *, transport=None):
        self.executor = executor
        self.url = os.getenv("JIMENG_GATEWAY_URL", "").rstrip("/")
        self.token = os.getenv("JIMENG_INTERNAL_TOKEN", "")
        self.organization = os.getenv("JIMENG_ORGANIZATION_ID", "")
        self.enabled = os.getenv("JIMENG_ENABLED", "false").lower() == "true"
        self.client = httpx.Client(trust_env=False, follow_redirects=False, timeout=120, transport=transport)

    def configured(self) -> bool:
        parsed = urlsplit(self.url)
        return bool(
            self.organization
            and len(self.token) >= 32
            and parsed.scheme in {"http", "https"}
            and parsed.hostname
            and not (parsed.username or parsed.password or parsed.query or parsed.fragment)
        )

    def capabilities(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for model, bounds in MODELS.items():
            lim = limits(model)
            result.append(
                {
                    "route": "jimeng",
                    "provider": "jimeng",
                    "model": model,
                    "enabled": self.enabled,
                    "configured": self.configured(),
                    "readiness": "not_checked",
                    "limit_scope": "adapter",
                    "duration_seconds": {"minimum": bounds[0], "maximum": bounds[1]},
                    "resolutions": list(RESOLUTIONS[model]),
                    "aspect_ratios": list(RATIOS),
                    "modes": list(MODES[model]),
                    "reference_limits": {k: lim[k] for k in ("images", "videos", "audios")},
                    "poll": True,
                    "cancel": False,
                    "callback": False,
                    "verification_status": "not_recorded",
                }
            )
        return result

    def normalize(
        self,
        *,
        model: str,
        prompt: str | None = None,
        duration_seconds: int | None = None,
        aspect_ratio: str | None = None,
        mode: str | None = None,
        resolution: str | None = None,
        references: dict[str, Any] | None = None,
        workflow_params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if model not in MODELS:
            raise ValueError("unsupported_jimeng_model")
        if model == "kling_4_5_preview_promote":
            wp = workflow_params or {}
            source_task = str(wp.get("source_video_task_id") or "").strip()
            if not source_task:
                raise ValueError("source_video_task_id_required")
            res = (resolution or "1080p").lower()
            if res not in RESOLUTIONS[model]:
                raise ValueError("unsupported_resolution")
            return {
                "model_id": model,
                "operation": "video.promote_sample",
                "source_video_task_id": source_task,
                "parameters": {"resolution": res},
            }

        low, high = MODELS[model]
        dur = low if duration_seconds is None else duration_seconds
        if type(dur) is not int or not low <= dur <= high:
            raise ValueError("unsupported_duration")
        ratio = aspect_ratio or "16:9"
        if ratio not in RATIOS:
            raise ValueError("unsupported_ratio")
        res = (resolution or DEFAULT_RESOLUTIONS[model]).lower()
        if res not in RESOLUTIONS[model]:
            raise ValueError("unsupported_resolution")
        refs = references or {}
        img_n = len(refs.get("images") or [])
        vid_n = len(refs.get("videos") or [])
        aud_n = len(refs.get("audios") or [])
        lim = limits(model)
        if img_n > lim["images"] or vid_n > lim["videos"] or aud_n > lim["audios"] or (img_n + vid_n + aud_n) > lim["total"]:
            raise ValueError("unsupported_references")

        resolved_mode = mode
        if not resolved_mode:
            if vid_n > 0 or aud_n > 0 or img_n > 2:
                resolved_mode = "reference_to_video"
            elif img_n == 2:
                resolved_mode = "first_last_frame_to_video"
            elif img_n == 1:
                resolved_mode = "image_to_video"
            else:
                resolved_mode = "text_to_video"
        if resolved_mode not in MODES[model]:
            raise ValueError("unsupported_mode")
        text = (prompt or "").strip()
        if resolved_mode == "text_to_video" and not text:
            raise ValueError("invalid_prompt")
        if len(text) > 20000:
            raise ValueError("invalid_prompt")

        return {
            "model_id": model,
            "operation": "video.generate",
            "parameters": {
                "prompt": text,
                "mode": resolved_mode,
                "resolution": res,
                "aspect_ratio": ratio,
                "duration_seconds": dur,
            },
            "references": refs,
        }

    def submit_call(self, payload: dict[str, Any]) -> dict[str, Any]:
        resp = self.client.post(
            f"{self.url}/v1/calls",
            json=payload,
            headers={"Authorization": f"Bearer {self.token}"},
        )
        resp.raise_for_status()
        return resp.json()

    def poll_call(self, call_id: str, organization_id: str) -> dict[str, Any]:
        resp = self.client.get(
            f"{self.url}/v1/calls/{call_id}",
            headers={"Authorization": f"Bearer {self.token}", "X-VF-Organization-Id": organization_id},
        )
        resp.raise_for_status()
        return resp.json()
