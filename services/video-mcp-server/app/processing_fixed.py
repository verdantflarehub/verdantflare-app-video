"""Validate one fixed MP4 before depth extraction or 2x RIFE interpolation."""
import json
import subprocess
from fractions import Fraction


def parameters(route, args, *, preflight=False):
    fields = {"source_artifact_id", "project_id"}
    selectors = {"route", "operation", "mode"}
    if preflight:
        fields.update(selectors)
        if any(args[key] != route for key in selectors if key in args):
            raise ValueError("conflicting_processing_route")
    else:
        fields.add("idempotency_key")
    if route == "depth":
        fields.update(("model", "output_format"))
        if args.get("model", "video-depth-anything") != "video-depth-anything" or args.get("output_format", "mp4") != "mp4":
            raise ValueError("unsupported_depth_parameters")
        params = dict(output_format="mp4")
    elif route == "interpolate":
        fields.update(("backend", "target_fps_num", "target_fps_den"))
        num, den = args.get("target_fps_num", 48), args.get("target_fps_den", 1)
        if (args.get("backend", "rife") != "rife" or type(num) is not int or type(den) is not int
                or not 1 <= num <= 120000 or not 1 <= den <= 1001 or num > 120 * den):
            raise ValueError("invalid_target_frame_rate")
        fps = Fraction(num, den)
        params = dict(target_fps_num=fps.numerator, target_fps_den=fps.denominator)
    else:
        raise ValueError("invalid_processing_route")
    if args.keys() - fields:
        raise ValueError("unsupported_parameter")
    return params


def inspect_source(path, route, params):
    # Inspect stream metadata here. Frame timestamps and GPU availability
    # are checked by the runtime, not inferred from the container.
    try:
        proc = subprocess.run(["ffprobe", "-v", "error", "-protocol_whitelist", "file,pipe", "-f", "mov",
                               "-show_streams", "-of", "json", str(path)], capture_output=True, check=True, timeout=30)
        streams = json.loads(proc.stdout)["streams"]
        video, = (s for s in streams if s["codec_type"] == "video")
        width, height = video["width"], video["height"]
        rate = Fraction(video["avg_frame_rate"])
        if not 0 < rate <= 120 or width <= 0 or height <= 0 or width % 2 or height % 2:
            raise ValueError("invalid_geometry")
        if route in ("interpolate", "sr") and (
                width > 4096 or height > (2048 if route == "sr" else 4096)
                or sum(s["codec_type"] == "audio" for s in streams) > 1
                or video.get("pix_fmt") not in ("yuv420p", "yuvj420p")
                or video.get("color_transfer") not in (None, "unknown", "bt709")
                or video.get("sample_aspect_ratio") not in (None, "N/A", "1:1")
                or any(s.get("rotation", 0) for s in video.get("side_data_list", []))):
            raise ValueError("invalid_interpolation_media")
    except (ValueError, KeyError, TypeError, ZeroDivisionError, OSError, subprocess.SubprocessError) as exc:
        raise ValueError("invalid_source_media") from exc
    if route == "interpolate" and Fraction(params["target_fps_num"], params["target_fps_den"]) != 2 * rate:
        raise ValueError("invalid_target_frame_rate")
    if route == "sr":
        if params.get("backend") == "video-refvsr" and (
                (width, height) != (720, 1280) or abs(rate - 24) > Fraction(1, 4)
                or str(video.get("nb_frames")) not in {"49", "121"}
                or any(s.get("codec_name") != "aac" for s in streams if s["codec_type"] == "audio")):
            raise ValueError("invalid_refvsr_media")
        tw, th = params["target_width"], params["target_height"]
        if tw < width or th < height or tw * height != th * width:
            raise ValueError("invalid_target_geometry")
    return dict(width=width, height=height, frame_rate=video["avg_frame_rate"])
