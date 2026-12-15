"""Runtime errors shared by HTTP/queue code and the GPU worker."""


class RuntimeErrorCode(RuntimeError):
    def __init__(
        self,
        code: str,
        *,
        metrics: dict | None = None,
        detail: str | None = None,
        retryable: bool | None = None,
    ):
        super().__init__(code)
        self.code = code
        self.runtime_metrics = metrics
        self.detail = detail
        self.retryable = retryable
