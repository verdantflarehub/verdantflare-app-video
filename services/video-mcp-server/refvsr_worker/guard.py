import time
from video_sr.gpu_guard import LeaseFenceGuard, StaleFenceError, _parse_expires_epoch


class Guard(LeaseFenceGuard):
    def renew_task(self, task_id: str, lease_id: str, fencing_token: int, expires_at: str) -> None:
        """Accept only a live extension of the current grant from the authenticated controller."""
        expiry = _parse_expires_epoch(expires_at)
        with self._lock:
            self.verify_before_inference(task_id)
            grant = self._task_grants[task_id]
            if (grant['lease_id'] != lease_id or grant['fencing_token'] != fencing_token
                    or not expiry or not time.time() < expiry <= time.time() + 600):
                raise StaleFenceError('invalid_renewal')
            grant['expires_epoch'] = max(expiry, grant['expires_epoch'])
