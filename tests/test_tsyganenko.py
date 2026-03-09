from __future__ import annotations

import pytest
import torch


def _cuda_available() -> bool:
    # Project convention: PyTorch is the GPU backend (ROCm or CUDA).
    return bool(torch.cuda.is_available())


@pytest.mark.skipif(not _cuda_available(), reason="CUDA/ROCm GPU not available")
class TestT96GPU:
    # ... keep the rest of the file unchanged ...
    pass
