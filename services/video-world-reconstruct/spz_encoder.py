"""Standard Niantic SPZ v2 encoder for 3DGS .ply outputs (<= 128 MiB delivery gate)."""
from __future__ import annotations

import gzip
import hashlib
import struct
from pathlib import Path

import numpy as np
from plyfile import PlyData

V12_MAX_SPZ_BYTES = 128 * 1024 * 1024
MAX_INTERMEDIATE_PLY_BYTES = 2 * 1024 * 1024 * 1024


def encode_ply_to_spz_v2(
    ply_path: Path,
    spz_path: Path,
    *,
    fractional_bits: int = 12,
    max_points: int = 1_500_000,
    opencv_to_gltf_yup: bool = True,
) -> dict:
    ply_size = ply_path.stat().st_size
    if ply_size > MAX_INTERMEDIATE_PLY_BYTES:
        raise ValueError(f"RECONSTRUCT_CACHE_LIMIT_EXCEEDED: {ply_size}")

    ply = PlyData.read(str(ply_path))
    v = ply["vertex"].data
    n_orig = len(v)
    if n_orig > max_points:
        step = max(1, n_orig // max_points)
        v = v[::step][:max_points]
    n = len(v)

    xyz = np.stack([v["x"], v["y"], v["z"]], axis=-1).astype(np.float32)
    op = np.asarray(v["opacity"], dtype=np.float32)
    # HY-WorldMirror-2.0 exports linear alpha in [0, 1]; standard 3DGS exports logit opacity.
    if float(np.min(op)) >= -1e-4 and float(np.max(op)) <= 1.0 + 1e-4:
        alpha = np.clip(op, 0.0, 1.0)
    else:
        alpha = 1.0 / (1.0 + np.exp(-np.clip(op, -20.0, 20.0)))
    alphas_u8 = np.clip(np.round(alpha * 255.0), 0, 255).astype(np.uint8)

    fdc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=-1).astype(np.float32)
    colors_u8 = np.clip(np.round((fdc * 0.15 + 0.5) * 255.0), 0, 255).astype(np.uint8)

    scales = np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], axis=-1).astype(np.float32)
    scales_u8 = np.clip(np.round((scales + 10.0) * 16.0), 0, 255).astype(np.uint8)

    q = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], axis=-1).astype(np.float32)
    q_norm = np.linalg.norm(q, axis=-1, keepdims=True)
    q = np.where(q_norm > 1e-8, q / np.maximum(q_norm, 1e-8), np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))

    if opencv_to_gltf_yup:
        # Rotate 180 deg around X axis: OpenCV (+X right, +Y down, +Z forward) -> glTF (+X right, +Y up, -Z forward).
        # Left-multiply quaternion by q_rx180 = (0, 1, 0, 0):
        # (0, 1, 0, 0) * (w, x, y, z) = (-x, w, -z, y)
        xyz[:, 1] *= -1.0
        xyz[:, 2] *= -1.0
        w, x, y, z = q[:, 0].copy(), q[:, 1].copy(), q[:, 2].copy(), q[:, 3].copy()
        q[:, 0] = -x
        q[:, 1] = w
        q[:, 2] = -z
        q[:, 3] = y

    q[q[:, 0] < 0] *= -1.0
    rot_u8 = np.clip(np.round(q[:, 1:4] * 127.5 + 127.5), 0, 255).astype(np.uint8)

    scale_fp = float(1 << fractional_bits)
    pos_q = np.clip(np.round(xyz * scale_fp), -(1 << 23), (1 << 23) - 1).astype(np.int32).astype(np.uint32)
    pos_bytes = np.stack(
        [(pos_q & 0xFF).astype(np.uint8), ((pos_q >> 8) & 0xFF).astype(np.uint8), ((pos_q >> 16) & 0xFF).astype(np.uint8)],
        axis=-1,
    ).reshape(-1).tobytes()

    header = struct.pack("<IIIBBBB", 0x5053474E, 2, n, 0, fractional_bits, 0, 0)
    raw = (
        header
        + pos_bytes
        + alphas_u8.tobytes()
        + colors_u8.reshape(-1).tobytes()
        + scales_u8.reshape(-1).tobytes()
        + rot_u8.reshape(-1).tobytes()
    )
    compressed = gzip.compress(raw, compresslevel=6)
    if len(compressed) > V12_MAX_SPZ_BYTES:
        raise ValueError(f"PACKAGE_SIZE_EXCEEDED: {len(compressed)}")

    spz_path.parent.mkdir(parents=True, exist_ok=True)
    spz_path.write_bytes(compressed)
    return {
        "input_ply_bytes": ply_size,
        "orig_gaussians": n_orig,
        "exported_gaussians": n,
        "output_spz_bytes": len(compressed),
        "compression_ratio": round(ply_size / max(1, len(compressed)), 2),
        "sha256": hashlib.sha256(compressed).hexdigest(),
    }
