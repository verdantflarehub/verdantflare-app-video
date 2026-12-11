"""Frame-exact media processing for the hmt-14s-v2 candidate recipe."""
from fractions import Fraction
from pathlib import Path
import os
import subprocess

import av


def probe_clip(path: Path, frames: int, size=None):
    with av.open(str(path)) as container:
        if len(container.streams.video) != 1 or len(container.streams.audio) > 1:
            raise ValueError("expected one video and at most one audio stream")
        video = container.streams.video[0]
        if size and (video.width, video.height) != size:
            raise ValueError("unexpected frame size")
        audio = container.streams.audio
        if audio and audio[0].codec_context.name != "aac":
            raise ValueError("source audio must be AAC")
        count = 0
        for frame in container.decode(video):
            if count >= frames:
                raise ValueError(f"source exceeds the {frames}-frame window")
            if frame.pts is None or frame.pts * frame.time_base != Fraction(count, 24):
                raise ValueError(f"expected 24 fps CFR starting at zero; frame {count} is off the 1/24-second grid")
            count += 1
        if count != frames:
            raise ValueError(f"expected {frames} frames, got {count}")
        return {"width": video.width, "height": video.height, "fps": 24, "frames": count,
                "duration_seconds": count / 24, "audio_codec": "aac" if audio else None}


def inspect_clip(path: Path, frames: int, size=None):
    return probe_clip(path, frames, size)["audio_codec"] is not None


def ffmpeg(*args):
    subprocess.run([os.environ.get("FFMPEG_BIN", "ffmpeg"), "-nostdin", "-hide_banner",
                    "-loglevel", "error", "-n", *map(str, args)], check=True)


def prepare_guide(source: Path, guide: Path):
    inspect_clip(source, 336)
    ffmpeg("-i", source, "-map", "0:v:0", "-vf",
           "scale=576:960:force_original_aspect_ratio=decrease,pad=576:960:(ow-iw)/2:(oh-ih)/2,setsar=1,tpad=stop=9:stop_mode=clone",
           "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", guide)
    inspect_clip(guide, 345, (576, 960))


def package_render(source: Path, rendered: Path, directory: Path, audio_mode: str):
    if audio_mode not in {"preserve_source", "mute"}:
        raise ValueError("unknown audio mode")
    has_audio = inspect_clip(source, 336)
    if inspect_clip(rendered, 345, (576, 960)):
        raise ValueError("unexpected Tela audio")
    preserve = audio_mode == "preserve_source" and has_audio
    audio = ["-map", "1:a:0", "-c:a", "copy"] if preserve else ["-an"]
    output = directory / "output.mp4"
    comparison = directory / "comparison.mp4"
    ffmpeg("-i", rendered, "-i", source, "-map", "0:v:0", "-vf", "trim=end_frame=336",
           *audio, "-c:v", "libx264", "-pix_fmt", "yuv420p", output)
    ffmpeg("-i", source, "-i", output, "-filter_complex",
           "[0:v]scale=576:960:force_original_aspect_ratio=decrease,pad=576:960:(ow-iw)/2:(oh-ih)/2,setsar=1[left];[left][1:v]hstack=inputs=2[v]",
           "-map", "[v]", *audio, "-c:v", "libx264", "-pix_fmt", "yuv420p", comparison)
    for path, size in ((output, (576, 960)), (comparison, (1152, 960))):
        if inspect_clip(path, 336, size) != preserve:
            raise ValueError("audio policy mismatch")
    return {"audio_policy": audio_mode if has_audio else "source_audio_absent"}
