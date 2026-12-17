"""Isolated LatentSync 1.6 inference entrypoint using local offline model weights."""

from __future__ import annotations

from fractions import Fraction
import argparse
import json
import math
import os
from pathlib import Path
import subprocess

from accelerate.utils import set_seed
import cv2
from DeepCache import DeepCacheSDHelper
from diffusers import AutoencoderKL, DDIMScheduler
from einops import rearrange
from latentsync.models.unet import UNet3DConditionModel
from latentsync.pipelines.lipsync_pipeline import LipsyncPipeline
from latentsync.whisper.audio2feature import Audio2Feature
import numpy as np
from omegaconf import OmegaConf
import torch
import torchvision
from torchvision import transforms

from video_lipsync.paste_back import (
    PasteBackStats,
    extract_align_landmarks3,
    loop_frames_pingpong,
    paste_back_frame,
    restore_onto_native_frames,
    smooth_landmarks_sequence,
)


def _align_warp_face_border(restorer, img: np.ndarray, landmarks3: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Warp face crop with BORDER_REPLICATE instead of upstream 127-gray fill to prevent edge artifacts."""
    affine_matrix, _ = restorer.transformation_from_points(
        landmarks3, restorer.face_template, smooth=False, p_bias=None
    )
    mat = np.asarray(affine_matrix, dtype=np.float32)
    cropped_face = cv2.warpAffine(
        img,
        mat,
        (int(restorer.face_size[0]), int(restorer.face_size[1])),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return cropped_face, mat


class SeamlessLipsyncPipeline(LipsyncPipeline):
    """LipsyncPipeline subclass with sub-nasal soft-mask paste-back, Lab color matching, and yaw safety.

    Note: Must NOT override __init__ because diffusers.DiffusionPipeline.components inspects
    inspect.signature(self.__init__).parameters against registered module names.
    """

    def affine_transform_video(self, video_frames: np.ndarray):
        raw_landmarks: list[np.ndarray | None] = []
        for frame in video_frames:
            bbox, lmk_106 = self.image_processor.face_detector(frame)
            if bbox is None or lmk_106 is None:
                raw_landmarks.append(None)
            else:
                raw_landmarks.append(np.asarray(lmk_106, dtype=np.float32))

        first_valid = next((lmk for lmk in raw_landmarks if lmk is not None), None)
        if first_valid is None:
            raise RuntimeError("Face not detected in any video frame")

        smoothed_landmarks = smooth_landmarks_sequence(raw_landmarks)
        self._frame_landmarks = smoothed_landmarks

        # Build fallback landmarks solely for cropping missing-face frames so UNet batching stays intact;
        # paste_back_frame still sees None in self._frame_landmarks and passes those frames through untouched.
        crop_landmarks: list[np.ndarray] = []
        last_valid = first_valid
        for lmk in smoothed_landmarks:
            if lmk is not None:
                last_valid = lmk
            crop_landmarks.append(last_valid)

        faces = []
        boxes = []
        affine_matrices = []
        resolution = int(self.image_processor.resolution)
        for frame, lmk in zip(video_frames, crop_landmarks):
            landmarks3 = np.round(extract_align_landmarks3(lmk))
            face_crop, affine_mat = _align_warp_face_border(self.image_processor.restorer, frame, landmarks3)
            box = [0, 0, face_crop.shape[1], face_crop.shape[0]]
            face_resized = cv2.resize(face_crop, (resolution, resolution), interpolation=cv2.INTER_LANCZOS4)
            face_tensor = rearrange(torch.from_numpy(face_resized), "h w c -> c h w")
            faces.append(face_tensor)
            boxes.append(box)
            affine_matrices.append(affine_mat)

        return torch.stack(faces), boxes, affine_matrices

    def loop_video(self, whisper_chunks: list, video_frames: np.ndarray):
        if len(whisper_chunks) > len(video_frames):
            faces, boxes, affine_matrices = self.affine_transform_video(video_frames)
            base_landmarks = list(self._frame_landmarks)
            num_loops = math.ceil(len(whisper_chunks) / len(video_frames))
            loop_video_frames = []
            loop_faces = []
            loop_boxes = []
            loop_affine_matrices = []
            loop_landmarks: list[np.ndarray | None] = []
            for i in range(num_loops):
                if i % 2 == 0:
                    loop_video_frames.append(video_frames)
                    loop_faces.append(faces)
                    loop_boxes += boxes
                    loop_affine_matrices += affine_matrices
                    loop_landmarks += base_landmarks
                else:
                    loop_video_frames.append(video_frames[::-1])
                    loop_faces.append(faces.flip(0))
                    loop_boxes += boxes[::-1]
                    loop_affine_matrices += affine_matrices[::-1]
                    loop_landmarks += base_landmarks[::-1]

            video_frames = np.concatenate(loop_video_frames, axis=0)[: len(whisper_chunks)]
            faces = torch.cat(loop_faces, dim=0)[: len(whisper_chunks)]
            boxes = loop_boxes[: len(whisper_chunks)]
            affine_matrices = loop_affine_matrices[: len(whisper_chunks)]
            self._frame_landmarks = loop_landmarks[: len(whisper_chunks)]
        else:
            video_frames = video_frames[: len(whisper_chunks)]
            faces, boxes, affine_matrices = self.affine_transform_video(video_frames)

        return video_frames, faces, boxes, affine_matrices

    def restore_video(self, faces: torch.Tensor, video_frames: np.ndarray, boxes: list, affine_matrices: list):
        video_frames = video_frames[: len(faces)]
        self.paste_back_stats = PasteBackStats()
        inferred_faces_rgb: list[np.ndarray] = []
        for index, face in enumerate(faces):
            x1, y1, x2, y2 = boxes[index]
            height = int(y2 - y1)
            width = int(x2 - x1)
            face_resized = torchvision.transforms.functional.resize(
                face, size=(height, width), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True
            )
            face_rgb = rearrange(face_resized, "c h w -> h w c")
            face_rgb = ((face_rgb / 2.0 + 0.5).clamp(0.0, 1.0) * 255.0).to(torch.uint8).cpu().numpy()
            inferred_faces_rgb.append(face_rgb)

        native_src = getattr(self, "_native_source_frames", None)
        native_fps = float(getattr(self, "_native_fps", 25.0) or 25.0)
        if native_src is not None and len(native_src) > 0 and abs(native_fps - 25.0) > 1e-3:
            target_native_count = max(1, int(round(len(inferred_faces_rgb) * native_fps / 25.0)))
            native_seq = loop_frames_pingpong(native_src, target_native_count)
            raw_native_lmk: list[np.ndarray | None] = []
            for frame in native_seq:
                bbox, lmk_106 = self.image_processor.face_detector(frame)
                if bbox is None or lmk_106 is None:
                    raw_native_lmk.append(None)
                else:
                    raw_native_lmk.append(np.asarray(lmk_106, dtype=np.float32))
            smoothed_native_lmk = smooth_landmarks_sequence(raw_native_lmk)
            first_valid = next((lmk for lmk in smoothed_native_lmk if lmk is not None), None)
            native_affines: list[np.ndarray] = []
            if first_valid is None:
                ident = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
                native_affines = [ident for _ in range(len(native_seq))]
            else:
                last_valid = first_valid
                for frame, lmk in zip(native_seq, smoothed_native_lmk):
                    if lmk is not None:
                        last_valid = lmk
                    landmarks3 = np.round(extract_align_landmarks3(last_valid))
                    _, affine_mat = _align_warp_face_border(self.image_processor.restorer, frame, landmarks3)
                    native_affines.append(affine_mat)
            stacked = restore_onto_native_frames(
                inferred_faces_rgb,
                native_seq,
                smoothed_native_lmk,
                native_affines,
                native_fps=native_fps,
                inferred_fps=25.0,
                stats=self.paste_back_stats,
            )
            self._native_restored_frames = stacked
        else:
            out_frames = []
            for index, face_rgb in enumerate(inferred_faces_rgb):
                mat = affine_matrices[index]
                if isinstance(mat, torch.Tensor):
                    mat = mat.detach().cpu().numpy()
                frame_landmarks = getattr(self, "_frame_landmarks", [])
                lmk = frame_landmarks[index] if index < len(frame_landmarks) else None
                out_frame = paste_back_frame(
                    video_frames[index],
                    face_rgb,
                    mat,
                    lmk,
                    stats=self.paste_back_stats,
                )
                out_frames.append(out_frame)
            stacked = np.stack(out_frames, axis=0)
            self._native_restored_frames = None

        stats_dict = self.paste_back_stats.to_dict()
        if stats_dict["high_yaw_degraded_frames"] > 0 or stats_dict["high_yaw_fallback_frames"] > 0 or stats_dict["faces_missing_frames"] > 0:
            print(
                f"[video-lipsync] paste-back warning: "
                f"missing_faces={stats_dict['faces_missing_frames']}, "
                f"high_yaw_degraded={stats_dict['high_yaw_degraded_frames']}, "
                f"high_yaw_fallback={stats_dict['high_yaw_fallback_frames']}",
                flush=True,
            )
        return stacked


def _read_native_rgb_frames(video_path: str, source_fps_str: str = "") -> tuple[np.ndarray, float, str]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open source video: {video_path}")
    fps_val = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    frames_rgb: list[np.ndarray] = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            frames_rgb.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if not frames_rgb:
        raise RuntimeError(f"No video frames decoded from {video_path}")
    if source_fps_str:
        frac = Fraction(source_fps_str)
        fps_val = float(frac)
        fps_str = f"{frac.numerator}/{frac.denominator}"
    else:
        frac = Fraction(fps_val).limit_denominator(1001)
        fps_str = f"{frac.numerator}/{frac.denominator}"
    return np.stack(frames_rgb, axis=0), fps_val, fps_str


def _write_native_rgb_video(video_out_path: str, frames_rgb: np.ndarray, fps_str: str) -> None:
    h, w = int(frames_rgb.shape[1]), int(frames_rgb.shape[2])
    ffmpeg_bin = os.environ.get("FFMPEG_BIN", "ffmpeg")
    cmd = [
        ffmpeg_bin, "-y", "-v", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}", "-framerate", fps_str,
        "-i", "-",
        "-c:v", "libx264", "-crf", "10", "-preset", "fast", "-pix_fmt", "yuv420p",
        video_out_path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for frame in frames_rgb:
            proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
    finally:
        proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("Failed to encode native-FPS restored video")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--latentsync_root", type=str, required=True)
    parser.add_argument("--model_root", type=str, required=True)
    parser.add_argument("--video_path", type=str, required=True)
    parser.add_argument("--audio_path", type=str, required=True)
    parser.add_argument("--video_out_path", type=str, required=True)
    parser.add_argument("--temp_dir", type=str, required=True)
    parser.add_argument("--inference_steps", type=int, default=20)
    parser.add_argument("--guidance_scale", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=1247)
    parser.add_argument("--source_fps", type=str, default="")
    parser.add_argument("--enable_deepcache", action="store_true")
    args = parser.parse_args()

    latentsync_root = Path(args.latentsync_root)
    model_root = Path(args.model_root)
    ckpt_link = latentsync_root / "checkpoints"
    if not ckpt_link.exists():
        ckpt_link.symlink_to(model_root / "checkpoints")
    config = OmegaConf.load(str(latentsync_root / "configs/unet/stage2_512.yaml"))

    is_fp16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] > 7
    dtype = torch.float16 if is_fp16 else torch.float32

    scheduler = DDIMScheduler.from_pretrained(str(latentsync_root / "configs"), local_files_only=True)
    whisper_name = "small.pt" if config.model.cross_attention_dim == 768 else "tiny.pt"
    whisper_path = str(model_root / "checkpoints/whisper" / whisper_name)

    audio_encoder = Audio2Feature(
        model_path=whisper_path,
        device="cuda",
        num_frames=config.data.num_frames,
        audio_feat_length=config.data.audio_feat_length,
    )

    vae = AutoencoderKL.from_pretrained(
        str(model_root / "sd-vae-ft-mse"),
        torch_dtype=dtype,
        local_files_only=True,
    )
    vae.config.scaling_factor = 0.18215
    vae.config.shift_factor = 0
    if hasattr(vae, "enable_slicing"):
        vae.enable_slicing()
    if hasattr(vae, "enable_tiling"):
        vae.enable_tiling()

    unet, _ = UNet3DConditionModel.from_pretrained(
        OmegaConf.to_container(config.model),
        str(model_root / "checkpoints/latentsync_unet.pt"),
        device="cpu",
    )
    unet = unet.to(dtype=dtype)

    temp_dir = Path(args.temp_dir)
    temp_dir.mkdir(parents=True, exist_ok=True)

    pipeline = SeamlessLipsyncPipeline(
        vae=vae,
        audio_encoder=audio_encoder,
        unet=unet,
        scheduler=scheduler,
    )
    native_frames, native_fps, native_fps_str = _read_native_rgb_frames(args.video_path, args.source_fps)
    pipeline._frame_landmarks = []
    pipeline._native_source_frames = native_frames
    pipeline._native_fps = native_fps
    pipeline._native_restored_frames = None
    pipeline.paste_back_stats = PasteBackStats()
    if os.environ.get("LIPSYNC_ENABLE_CPU_OFFLOAD", "1") == "1":
        try:
            pipeline.enable_model_cpu_offload()
        except Exception:
            pipeline = pipeline.to("cuda")
    else:
        pipeline = pipeline.to("cuda")

    if args.enable_deepcache:
        helper = DeepCacheSDHelper(pipe=pipeline)
        helper.set_params(cache_interval=3, cache_branch_id=0)
        helper.enable()

    if args.seed != -1:
        set_seed(args.seed)
    else:
        torch.seed()

    pipeline(
        video_path=args.video_path,
        audio_path=args.audio_path,
        video_out_path=args.video_out_path,
        num_frames=config.data.num_frames,
        num_inference_steps=args.inference_steps,
        guidance_scale=args.guidance_scale,
        weight_dtype=dtype,
        width=config.data.resolution,
        height=config.data.resolution,
        mask_image_path=config.data.mask_image_path,
        temp_dir=str(temp_dir),
    )
    native_restored = getattr(pipeline, "_native_restored_frames", None)
    if native_restored is not None:
        _write_native_rgb_video(args.video_out_path, native_restored, native_fps_str)
    stats_obj = getattr(pipeline, "paste_back_stats", None)
    if stats_obj is not None:
        stats_json = json.dumps(stats_obj.to_dict())
        for mpath in (Path(args.video_out_path).parent / "paste_back_metrics.json", temp_dir / "paste_back_metrics.json"):
            try:
                mpath.parent.mkdir(parents=True, exist_ok=True)
                mpath.write_text(stats_json, encoding="utf-8")
            except OSError:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
