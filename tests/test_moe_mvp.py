import pytest
import torch

from etc_mvp.runtime import build_moe_routing_metadata, moe_reference, run_moe


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _weights(num_experts=8):
    torch.manual_seed(2026)
    w1 = torch.randn((num_experts, 128, 256), device="cuda", dtype=torch.float32) * 0.02
    w2 = torch.randn((num_experts, 256, 128), device="cuda", dtype=torch.float32) * 0.02
    return w1, w2


def _topk(tokens, pattern, num_experts=8):
    if pattern == "random":
        return torch.randint(0, num_experts, (tokens, 2), device="cuda", dtype=torch.int64)
    if pattern == "uniform":
        vals = torch.arange(tokens * 2, device="cuda", dtype=torch.int64) % num_experts
        return vals.reshape(tokens, 2)
    if pattern == "skew":
        return torch.zeros((tokens, 2), device="cuda", dtype=torch.int64)
    if pattern == "empty_expert":
        vals = torch.arange(tokens * 2, device="cuda", dtype=torch.int64) % 2
        return vals.reshape(tokens, 2)
    raise AssertionError(pattern)


@pytest.mark.parametrize("tokens", [1, 8, 32, 128, 512])
@pytest.mark.parametrize("pattern", ["random", "uniform", "skew", "empty_expert"])
def test_moe_dynamic_correct_for_token_sizes_and_patterns(tokens, pattern):
    torch.manual_seed(1000 + tokens)
    x = torch.randn((tokens, 128), device="cuda", dtype=torch.float32)
    topk = _topk(tokens, pattern)
    w1, w2 = _weights()
    routing = build_moe_routing_metadata(topk, num_experts=8, block_t=16)
    ref = moe_reference(x, topk, w1, w2)
    y, stats = run_moe(x, topk, w1, w2, schedule="dynamic", num_workers=8, routing=routing)
    assert stats["error_flag"] == 0
    assert stats["kernel_launches"] == 1
    assert stats["launched_tasks"] == routing.num_tiles * 2
    assert torch.max(torch.abs(y - ref)).item() <= 1e-3


@pytest.mark.parametrize("pattern", ["random", "uniform", "skew", "empty_expert"])
def test_moe_static_dynamic_and_baseline_routing_patterns(pattern):
    tokens = 32
    torch.manual_seed(3030)
    x = torch.randn((tokens, 128), device="cuda", dtype=torch.float32)
    topk = _topk(tokens, pattern)
    w1, w2 = _weights()
    routing = build_moe_routing_metadata(topk, num_experts=8, block_t=16)
    ref = moe_reference(x, topk, w1, w2)
    outputs = {}
    for schedule in ("baseline", "static", "dynamic"):
        y, stats = run_moe(x, topk, w1, w2, schedule=schedule, num_workers=8, routing=routing)
        outputs[schedule] = y
        assert stats["error_flag"] == 0
        assert stats["kernel_launches"] == (3 if schedule == "baseline" else 1)
        assert torch.max(torch.abs(y - ref)).item() <= 1e-3
    assert torch.max(torch.abs(outputs["static"] - outputs["dynamic"])).item() <= 1e-4
