import pytest
import torch

from etc_mvp.ir import moe_graph, split_reduction_graph
from etc_mvp.runtime import (
    _plan_moe_static_tasks,
    _plan_split_static_tasks,
    build_moe_routing_metadata,
    dynamic_queue_selftest,
    event_tensor_selftest,
)


def test_graph_compile_templates():
    split = split_reduction_graph().compile(schedule="static", workload="split_reduction")
    assert split.schedule == "static"
    assert [task.name for task in split.task_grids] == ["partial_sum", "final_sum"]
    moe = moe_graph().compile(schedule="dynamic", workload="moe")
    assert moe.event_tensors[0].dynamic_wait_count


def test_split_static_plan_covers_tasks_once():
    tasks, offsets = _plan_split_static_tasks(7, 3)
    assert offsets[0] == 0
    assert offsets[-1] == len(tasks)
    assert all(a <= b for a, b in zip(offsets, offsets[1:]))
    partials = {(i, j) for task_type, i, j, _ in tasks if task_type == 0}
    finals = {i for task_type, i, _, _ in tasks if task_type == 1}
    assert partials == {(i, j) for i in range(7) for j in range(4)}
    assert finals == set(range(7))
    assert len(tasks) == 7 * 5


def test_moe_static_plan_uses_expert_owner_without_dropping_tiles():
    tile_experts = [0, 0, 3, 7, 7]
    tasks, offsets = _plan_moe_static_tasks(tile_experts, 4)
    assert offsets[-1] == len(tasks)
    gemm1 = [task for task in tasks if task[0] == 2]
    gemm2 = [task for task in tasks if task[0] == 3]
    assert sorted(task[1] for task in gemm1) == list(range(len(tile_experts)))
    assert sorted(task[1] for task in gemm2) == list(range(len(tile_experts)))


def test_routing_metadata_handles_empty_experts():
    topk = torch.tensor([[0, 0], [0, 0], [3, 3]], device="cuda" if torch.cuda.is_available() else "cpu")
    routing = build_moe_routing_metadata(topk, num_experts=8, block_t=2)
    assert routing.exp_indptr.detach().cpu().tolist() == [0, 4, 4, 4, 6, 6, 6, 6, 6]
    assert routing.tile_experts.detach().cpu().tolist() == [0, 0, 3]
    assert routing.tile_offsets.detach().cpu().tolist() == [0, 2, 4]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_event_tensor_runtime_selftest():
    out = event_tensor_selftest()
    assert out == {
        "counter": 0,
        "first_triggered": 0,
        "second_triggered": 1,
        "underflow_error": 1,
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_dynamic_queue_selftest_reports_overflow():
    ok = dynamic_queue_selftest(capacity=2)
    assert ok["pushed"] == 2
    assert ok["popped"] == 1
    assert ok["overflow_error"] == 0
    assert ok["first_task_type"] == 7

    overflow = dynamic_queue_selftest(capacity=1)
    assert overflow["pushed"] == 1
    assert overflow["overflow_error"] == 1
