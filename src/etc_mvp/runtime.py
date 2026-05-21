from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any, Iterable, Literal

import torch
from torch.utils.cpp_extension import load


ScheduleName = Literal["static", "dynamic", "baseline"]
ActivationName = Literal["relu", "silu"]


DEBUG_FIELDS = (
    "wait_iters",
    "notify_count",
    "queue_push",
    "queue_pop",
    "queue_max_depth",
    "completed_tasks",
    "error_flag",
    "underflow_count",
    "launched_tasks",
)


@dataclass(frozen=True)
class RoutingMetadata:
    sorted_token_ids: torch.Tensor
    exp_indptr: torch.Tensor
    tile_experts: torch.Tensor
    tile_offsets: torch.Tensor
    block_t: int

    @property
    def num_tiles(self) -> int:
        return int(self.tile_experts.numel())


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _sources() -> list[str]:
    root = _repo_root()
    return [
        str(root / "csrc" / "bindings.cpp"),
        str(root / "csrc" / "split_reduction.cu"),
        str(root / "csrc" / "moe_mvp.cu"),
    ]


@lru_cache(maxsize=1)
def load_extension(verbose: bool | None = None) -> Any:
    if verbose is None:
        verbose = os.environ.get("ETC_MVP_VERBOSE_BUILD") == "1"
    root = _repo_root()
    return load(
        name="etc_mvp_ext",
        sources=_sources(),
        extra_cflags=["-O3", f"-I{root / 'csrc'}"],
        extra_cuda_cflags=["-O3", "--use_fast_math", f"-I{root / 'csrc'}"],
        with_cuda=True,
        verbose=verbose,
    )


def _schedule_code(schedule: ScheduleName) -> int:
    table = {"static": 0, "dynamic": 1, "baseline": 2}
    try:
        return table[schedule]
    except KeyError as exc:
        raise ValueError(f"unsupported schedule: {schedule}") from exc


def _activation_code(activation: ActivationName) -> int:
    table = {"relu": 0, "silu": 1}
    try:
        return table[activation]
    except KeyError as exc:
        raise ValueError(f"unsupported activation: {activation}") from exc


def _default_workers() -> int:
    if not torch.cuda.is_available():
        return 1
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return max(1, min(int(props.multi_processor_count), 128))


def _stats(debug: torch.Tensor, kernel_launches: int, **extra: Any) -> dict[str, Any]:
    values = debug.detach().cpu().tolist()
    stats = {name: int(values[idx]) for idx, name in enumerate(DEBUG_FIELDS)}
    stats["kernel_launches"] = int(kernel_launches)
    stats.update(extra)
    return stats


def _require_cuda_tensor(tensor: torch.Tensor, name: str) -> None:
    if not tensor.is_cuda:
        raise ValueError(f"{name} must be a CUDA tensor")
    if tensor.dtype != torch.float32:
        raise ValueError(f"{name} must be float32")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def split_reduction_reference(a: torch.Tensor) -> torch.Tensor:
    if a.ndim != 2 or a.shape[1] != 128:
        raise ValueError("A must have shape [n * 32, 128]")
    return torch.sum(a, dim=1)


def run_split_reduction(
    a: torch.Tensor,
    *,
    schedule: ScheduleName = "static",
    num_workers: int | None = None,
    debug: bool = True,
) -> tuple[torch.Tensor, dict[str, Any]]:
    _require_cuda_tensor(a, "A")
    if a.ndim != 2 or a.shape[1] != 128 or a.shape[0] % 32 != 0:
        raise ValueError("A must have shape [n * 32, 128]")
    if num_workers is None:
        num_workers = _default_workers()
    ext = load_extension()
    c, _b, _events, debug_tensor = ext.split_reduction(
        a, _schedule_code(schedule), int(num_workers), bool(debug)
    )
    launches = 2 if schedule == "baseline" else 1
    n = int(a.shape[0] // 32)
    return c, _stats(debug_tensor, launches, n=n, schedule=schedule)


def _as_int32_cuda(tensor: torch.Tensor, name: str, device: torch.device) -> torch.Tensor:
    if tensor.device != device:
        tensor = tensor.to(device=device)
    if tensor.dtype != torch.int32:
        tensor = tensor.to(dtype=torch.int32)
    return tensor.contiguous()


def build_moe_routing_metadata(
    topk: torch.Tensor,
    *,
    num_experts: int,
    block_t: int = 16,
) -> RoutingMetadata:
    if topk.ndim != 2:
        raise ValueError("topk must have shape [T, K]")
    if num_experts <= 0:
        raise ValueError("num_experts must be positive")
    if block_t <= 0:
        raise ValueError("block_t must be positive")

    device = topk.device
    topk_cpu = topk.detach().to(device="cpu", dtype=torch.int64).contiguous()
    if topk_cpu.numel() and (
        int(topk_cpu.min().item()) < 0 or int(topk_cpu.max().item()) >= num_experts
    ):
        raise ValueError("topk contains an expert id outside [0, num_experts)")

    t, k = topk_cpu.shape
    pair_experts = topk_cpu.reshape(-1)
    pair_tokens = torch.arange(t, dtype=torch.int64).repeat_interleave(k)
    if pair_experts.numel():
        order = torch.argsort(pair_experts, stable=True)
        sorted_experts = pair_experts[order]
        sorted_token_ids = pair_tokens[order].to(torch.int32)
        counts = torch.bincount(sorted_experts, minlength=num_experts).to(torch.int32)
    else:
        sorted_token_ids = torch.empty(0, dtype=torch.int32)
        counts = torch.zeros(num_experts, dtype=torch.int32)

    exp_indptr = torch.empty(num_experts + 1, dtype=torch.int32)
    exp_indptr[0] = 0
    exp_indptr[1:] = torch.cumsum(counts, dim=0)

    tile_experts: list[int] = []
    tile_offsets: list[int] = []
    for expert in range(num_experts):
        start = int(exp_indptr[expert].item())
        end = int(exp_indptr[expert + 1].item())
        for offset in range(start, end, block_t):
            tile_experts.append(expert)
            tile_offsets.append(offset)

    return RoutingMetadata(
        sorted_token_ids=sorted_token_ids.to(device=device, non_blocking=True),
        exp_indptr=exp_indptr.to(device=device, non_blocking=True),
        tile_experts=torch.tensor(tile_experts, dtype=torch.int32, device=device),
        tile_offsets=torch.tensor(tile_offsets, dtype=torch.int32, device=device),
        block_t=block_t,
    )


def moe_reference(
    x: torch.Tensor,
    topk: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    *,
    activation: ActivationName = "relu",
) -> torch.Tensor:
    if x.ndim != 2 or w1.ndim != 3 or w2.ndim != 3 or topk.ndim != 2:
        raise ValueError("expected X [T,H], topk [T,K], W1 [E,H,I], W2 [E,I,H]")
    if x.dtype != torch.float32 or w1.dtype != torch.float32 or w2.dtype != torch.float32:
        raise ValueError("X, W1, and W2 must be float32")
    t, h = x.shape
    e, h1, i = w1.shape
    e2, i2, h2 = w2.shape
    if h != h1 or h != h2 or i != i2 or e != e2:
        raise ValueError("inconsistent MoE tensor shapes")
    topk_i64 = topk.to(device=x.device, dtype=torch.long)
    y = torch.zeros((t, h), device=x.device, dtype=torch.float32)
    for expert in range(e):
        positions = topk_i64 == expert
        if not bool(positions.any().item()):
            continue
        token_ids = torch.nonzero(positions, as_tuple=False)[:, 0]
        hidden = x.index_select(0, token_ids).matmul(w1[expert])
        if activation == "relu":
            hidden = torch.relu(hidden)
        elif activation == "silu":
            hidden = torch.nn.functional.silu(hidden)
        else:
            raise ValueError(f"unsupported activation: {activation}")
        out = hidden.matmul(w2[expert])
        y.index_add_(0, token_ids, out)
    return y


def run_moe(
    x: torch.Tensor,
    topk: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    *,
    schedule: ScheduleName = "dynamic",
    num_workers: int | None = None,
    block_t: int = 16,
    activation: ActivationName = "relu",
    routing: RoutingMetadata | None = None,
    debug: bool = True,
) -> tuple[torch.Tensor, dict[str, Any]]:
    _require_cuda_tensor(x, "X")
    _require_cuda_tensor(w1, "expert_weight_1")
    _require_cuda_tensor(w2, "expert_weight_2")
    if x.ndim != 2 or w1.ndim != 3 or w2.ndim != 3:
        raise ValueError("expected X [T,H], W1 [E,H,I], W2 [E,I,H]")
    if not (x.shape[1] == 128 and w1.shape[1] == 128 and w1.shape[2] == 256):
        raise ValueError("MVP CUDA kernel expects H=128 and I=256")
    if not (w2.shape[0] == w1.shape[0] and w2.shape[1] == 256 and w2.shape[2] == 128):
        raise ValueError("MVP CUDA kernel expects W2 [E,256,128]")
    if topk.shape[0] != x.shape[0]:
        raise ValueError("topk and X must have the same token dimension")
    if num_workers is None:
        num_workers = _default_workers()
    if routing is None:
        routing = build_moe_routing_metadata(topk, num_experts=int(w1.shape[0]), block_t=block_t)
    if routing.block_t != block_t:
        raise ValueError("routing metadata block_t does not match the requested block_t")
    device = x.device
    ext = load_extension()
    y, _hidden, _events, debug_tensor = ext.moe_mvp(
        x,
        _as_int32_cuda(routing.sorted_token_ids, "sorted_token_ids", device),
        _as_int32_cuda(routing.exp_indptr, "exp_indptr", device),
        _as_int32_cuda(routing.tile_experts, "tile_experts", device),
        _as_int32_cuda(routing.tile_offsets, "tile_offsets", device),
        w1.contiguous(),
        w2.contiguous(),
        _schedule_code(schedule),
        int(num_workers),
        int(block_t),
        _activation_code(activation),
        bool(debug),
    )
    launches = 3 if schedule == "baseline" else 1
    return y, _stats(
        debug_tensor,
        launches,
        tokens=int(x.shape[0]),
        num_tiles=int(routing.num_tiles),
        schedule=schedule,
        block_t=block_t,
    )


def event_tensor_selftest() -> dict[str, int]:
    ext = load_extension()
    out = ext.event_tensor_selftest().detach().cpu().tolist()
    return {
        "counter": int(out[0]),
        "first_triggered": int(out[1]),
        "second_triggered": int(out[2]),
        "underflow_error": int(out[3]),
    }


def dynamic_queue_selftest(capacity: int = 2) -> dict[str, int]:
    ext = load_extension()
    out = ext.dynamic_queue_selftest(int(capacity)).detach().cpu().tolist()
    return {
        "pushed": int(out[0]),
        "popped": int(out[1]),
        "overflow_error": int(out[2]),
        "first_task_type": int(out[3]),
    }


def _plan_split_static_tasks(n: int, num_workers: int) -> tuple[list[tuple[int, int, int, int]], list[int]]:
    workers: list[list[tuple[int, int, int, int]]] = [[] for _ in range(num_workers)]
    for i in range(n):
        for j in range(4):
            workers[(i * 4 + j) % num_workers].append((0, i, j, 0))
    for i in range(n):
        workers[i % num_workers].append((1, i, 0, 0))
    offsets = [0]
    tasks: list[tuple[int, int, int, int]] = []
    for bucket in workers:
        tasks.extend(bucket)
        offsets.append(len(tasks))
    return tasks, offsets


def _plan_moe_static_tasks(
    tile_experts: Iterable[int],
    num_workers: int,
) -> tuple[list[tuple[int, int, int, int]], list[int]]:
    workers: list[list[tuple[int, int, int, int]]] = [[] for _ in range(num_workers)]
    experts = list(int(x) for x in tile_experts)
    for tile_id, expert in enumerate(experts):
        workers[expert % num_workers].append((2, tile_id, expert, 0))
    for tile_id, expert in enumerate(experts):
        workers[expert % num_workers].append((3, tile_id, expert, 0))
    offsets = [0]
    tasks: list[tuple[int, int, int, int]] = []
    for bucket in workers:
        tasks.extend(bucket)
        offsets.append(len(tasks))
    return tasks, offsets


def cuda_event_median_ms(fn, *, warmup: int = 20, iters: int = 100) -> tuple[float, list[float]]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples: list[float] = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(float(start.elapsed_time(end)))
    return float(median(samples)), samples


def wall_median_ms(fn, *, warmup: int = 20, iters: int = 100) -> tuple[float, list[float]]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples: list[float] = []
    for _ in range(iters):
        torch.cuda.synchronize()
        start = perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append((perf_counter() - start) * 1000.0)
    return float(median(samples)), samples
