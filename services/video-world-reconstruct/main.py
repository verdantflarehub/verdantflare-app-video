"""Internal HTTP runtime for 5090 WorldMirror 2.0 3DGS reconstruction (port 8000)."""
from __future__ import annotations

import hashlib
import os
import time
import uuid
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field


class ReconstructRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    project_id: str = Field(min_length=1, max_length=128)
    idempotency_key: str = Field(min_length=1, max_length=128)
    input_dir: str = Field(min_length=1, max_length=512)
    route: str = "route_a_worldmirror2"
    target_size: int = 518
    max_points: int = 250_000


def _default_worldmirror_runner(req: ReconstructRequest, out_dir: Path) -> dict[str, Any]:
    """Run real HY-WorldMirror-2.0 forward inference + SPZ v2 compression on RTX 5090."""
    import sys
    import types
    import torch
    import torch.nn.functional as F
    from spz_encoder import encode_ply_to_spz_v2

    repo_root = os.environ.get("WORLDMIRROR_REPO_ROOT", "/work/hyworld2/repo")
    weights_root = os.environ.get("WORLDMIRROR_WEIGHTS_ROOT", "/models")
    subfolder = os.environ.get("WORLDMIRROR_SUBFOLDER", "HY-WorldMirror-2.0")

    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    if "flash_attn_interface" not in sys.modules:
        fa = types.ModuleType("flash_attn_interface")

        def _sdpa(q, k, v, dropout_p=0.0, softmax_scale=None, causal=False, **kw):
            out = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
                dropout_p=dropout_p, is_causal=causal, scale=softmax_scale,
            )
            return out.transpose(1, 2).contiguous()

        fa.flash_attn_func = _sdpa
        sys.modules["flash_attn_interface"] = fa
    if "gsplat" not in sys.modules:
        gm = types.ModuleType("gsplat")
        gm.__path__ = []
        gr = types.ModuleType("gsplat.rendering")
        gr.rasterization = lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("rasterization disabled"))
        gs = types.ModuleType("gsplat.strategy")
        gs.DefaultStrategy = type("DefaultStrategy", (), {})
        gm.rendering, gm.strategy = gr, gs
        sys.modules["gsplat"], sys.modules["gsplat.rendering"], sys.modules["gsplat.strategy"] = gm, gr, gs

    from hyworld2.worldrecon.pipeline import WorldMirrorPipeline

    os.environ["HF_HUB_OFFLINE"] = "1"
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    pipe = WorldMirrorPipeline.from_pretrained(weights_root, subfolder=subfolder, enable_bf16=True)
    res_dir = Path(pipe(
        req.input_dir,
        output_path=str(out_dir),
        target_size=req.target_size,
        save_depth=True,
        save_normal=True,
        save_gs=True,
        save_camera=True,
        save_points=False,
        save_rendered=False,
        apply_sky_mask=False,
        apply_edge_mask=True,
        compress_gs_max_points=450_000,
        strict_output_path=str(out_dir),
    ))
    elapsed = round(time.perf_counter() - t0, 3)
    peak_vram_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)
    # Release model & CUDA allocator cache immediately (epoch_unload hygiene)
    import gc
    del pipe
    gc.collect()
    torch.cuda.empty_cache()
    ply_path = res_dir / "gaussians.ply"
    spz_path = out_dir / "scene.spz"
    spz_meta = encode_ply_to_spz_v2(ply_path, spz_path, max_points=req.max_points)
    return {
        "engine_version": "HY-WorldMirror-2.0",
        "elapsed_sec": elapsed,
        "peak_vram_mib": peak_vram_mib,
        "spz_path": str(spz_path),
        "spz_bytes": spz_meta["output_spz_bytes"],
        "spz_sha256": spz_meta["sha256"],
        "exported_gaussians": spz_meta["exported_gaussians"],
    }


def create_app(
    *,
    workspace_root: str | Path | None = None,
    runner: Callable[[ReconstructRequest, Path], dict[str, Any]] | None = None,
) -> FastAPI:
    app = FastAPI(title="video-world-reconstruct", version="0.1.0")
    ws_root = Path(workspace_root or os.environ.get("WORLD_RECONSTRUCT_WORKSPACE", "/workspace"))
    ws_root.mkdir(parents=True, exist_ok=True)
    exec_runner = runner or _default_worldmirror_runner
    tasks: dict[str, dict[str, Any]] = {}
    idem_index: dict[tuple[str, str], str] = {}

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "video-world-reconstruct",
            "owner": "verdantflare-app-video",
            "engine_route": "route_a_worldmirror2",
            "engine_version": "HY-WorldMirror-2.0",
            "peak_budget_mib": int(os.environ.get("WORLD_RECONSTRUCT_PEAK_BUDGET_MIB", "10240")),
        }

    @app.post("/v1/reconstruct")
    def reconstruct(
        req: ReconstructRequest,
        x_station_lease_id: str | None = Header(default=None),
        x_station_fencing_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        if req.route == "route_b_projection_stub":
            raise HTTPException(status_code=501, detail={"code": "ENGINE_ROUTE_NOT_ENABLED_IN_PHASE1"})
        if req.route != "route_a_worldmirror2":
            raise HTTPException(status_code=400, detail={"code": "UNSUPPORTED_ENGINE_ROUTE"})

        key = (req.project_id, req.idempotency_key)
        if key in idem_index:
            return tasks[idem_index[key]]

        task_id = f"wr_{uuid.uuid4().hex[:16]}"
        out_dir = ws_root / task_id
        out_dir.mkdir(parents=True, exist_ok=True)
        result = exec_runner(req, out_dir)
        record = {
            "task_id": task_id,
            "project_id": req.project_id,
            "idempotency_key": req.idempotency_key,
            "owner": "verdantflare-app-video",
            "lease_id": x_station_lease_id or "",
            "fencing_token": x_station_fencing_token or "",
            "status": "completed",
            "worker_settled": True,
            "result": result,
            "out_dir": str(out_dir),
        }
        tasks[task_id] = record
        idem_index[key] = task_id
        return {k: v for k, v in record.items() if k != "out_dir"}

    @app.get("/v1/tasks/{task_id}")
    def get_task(task_id: str, x_project_id: str = Header(default="")) -> dict[str, Any]:
        rec = tasks.get(task_id)
        if not rec:
            raise HTTPException(status_code=404, detail={"code": "TASK_NOT_FOUND"})
        if rec["project_id"] != x_project_id:
            raise HTTPException(status_code=403, detail={"code": "PERMISSION_DENIED"})
        return {k: v for k, v in rec.items() if k != "out_dir"}

    @app.get("/v1/tasks/{task_id}/files/{filename}")
    def read_file(task_id: str, filename: str, x_project_id: str = Header(default="")) -> FileResponse:
        rec = tasks.get(task_id)
        if not rec:
            raise HTTPException(status_code=404, detail={"code": "TASK_NOT_FOUND"})
        if rec["project_id"] != x_project_id:
            raise HTTPException(status_code=403, detail={"code": "PERMISSION_DENIED"})
        if Path(filename).name != filename or Path(filename).suffix.lower() != ".spz":
            raise HTTPException(status_code=400, detail={"code": "INVALID_DELIVERY_FILE"})
        fpath = Path(rec["out_dir"]) / filename
        if not fpath.is_file():
            raise HTTPException(status_code=404, detail={"code": "FILE_NOT_FOUND"})
        return FileResponse(str(fpath), media_type="model/spz")

    return app


app = create_app()
