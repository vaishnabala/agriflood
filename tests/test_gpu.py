import pytest
import torch


@pytest.mark.gpu
def test_cuda_matmul_and_amp() -> None:
    x = torch.randn(256, 256, device="cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        y = x @ x
    assert y.is_cuda
    assert torch.isfinite(y).all()


def test_cpu_matmul_always_runs() -> None:
    x = torch.eye(4)
    assert torch.equal(x @ x, x)
