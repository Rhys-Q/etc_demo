import pytest
import torch

from etc_mvp.runtime import run_split_reduction, split_reduction_reference


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("n", [1, 2, 7, 32, 128])
def test_split_reduction_static_dynamic_and_baseline(n):
    torch.manual_seed(1234 + n)
    a = torch.randn((n * 32, 128), device="cuda", dtype=torch.float32)
    ref = split_reduction_reference(a)
    outputs = {}
    for schedule in ("baseline", "static", "dynamic"):
        y, stats = run_split_reduction(a, schedule=schedule, num_workers=8)
        outputs[schedule] = y
        assert stats["error_flag"] == 0
        assert stats["kernel_launches"] == (2 if schedule == "baseline" else 1)
        assert stats["launched_tasks"] == n * 5
        assert torch.max(torch.abs(y - ref)).item() <= 1e-4
    assert torch.equal(outputs["static"], outputs["dynamic"])
