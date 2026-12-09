"""设备选择工具：统一 cuda > mps > cpu 的优先级链。

不要在脚本里直接写 ``torch.device("cuda" if ... else "cpu")``，
否则 Apple Silicon 上会静默退回 CPU 训练。
"""

from __future__ import annotations

import torch


def resolve_device(spec: str | torch.device | None = "auto") -> torch.device:
    """按优先级解析设备。

    spec 为 ``"auto"`` / ``None`` 时自动选择：CUDA → MPS → CPU。
    传入具体值（如 ``"cuda:1"``、``"cpu"``）则原样使用。
    """
    if spec is not None and spec != "auto":
        return spec if isinstance(spec, torch.device) else torch.device(spec)

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")