"""Run one Linux supervisor per motion-transfer worker pod."""
import os
import fcntl
from pathlib import Path

import uvicorn
from h3_character_swap.fence import EpochLeaseFenceGuard, enable_child_subreaper, read_runtime_identity

from .api import create_app
from .supervisor import Supervisor
from .weights import WeightError, verify_weights


def main():
    root = Path(os.environ.get("MOTION_TASK_ROOT", "/data/projects/motion-transfer/tasks"))
    root.mkdir(parents=True, exist_ok=True)
    # This descriptor is also held by the sampling process. A replacement
    # cannot certify settlement while a previous sampler still owns the lock.
    slot = (root / "supervisor.lock").open("a+b")
    fcntl.flock(slot, fcntl.LOCK_EX | fcntl.LOCK_NB)
    fence = EpochLeaseFenceGuard(state_path=root / "gpu_guard_state.json")
    if fence.policy != "enforce":
        raise RuntimeError("VIDEO_GPU_GRANT_POLICY must enforce scheduler grants")
    if not enable_child_subreaper():
        raise RuntimeError("Linux child subreaper required")
    supervisor = Supervisor(root, fence, read_runtime_identity(), slot_fd=slot.fileno())
    supervisor.recover()
    try:
        verify_weights(Path(os.environ["MOTION_MODEL_ROOT"]), os.environ["MOTION_CHECKPOINT"], os.environ["MOTION_LORA"])
    except WeightError as exc:
        supervisor.model_error = exc.code
    uvicorn.run(create_app(supervisor, root), host="0.0.0.0", port=int(os.environ.get("PORT", "8000")), workers=1)


if __name__ == "__main__":
    main()
