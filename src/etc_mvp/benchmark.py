from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Iterable

import torch

from .runtime import (
    build_moe_routing_metadata,
    cuda_event_median_ms,
    moe_reference,
    run_moe,
    run_split_reduction,
    split_reduction_reference,
    wall_median_ms,
)


@dataclass(frozen=True)
class BenchRow:
    workload: str
    shape: str
    scheduler: str
    kernel_ms: float
    wrapper_ms: float
    max_error: float
    kernel_launches: int
    error_flag: int
    queue_push: int
    queue_pop: int
    queue_max_depth: int

    def as_dict(self) -> dict[str, object]:
        return self.__dict__.copy()


def _p90(samples: list[float]) -> float:
    if not samples:
        return 0.0
    idx = min(len(samples) - 1, int(round(0.9 * (len(samples) - 1))))
    return sorted(samples)[idx]


def bench_split(
    ns: Iterable[int],
    *,
    warmup: int = 20,
    iters: int = 100,
    num_workers: int | None = None,
) -> list[BenchRow]:
    rows: list[BenchRow] = []
    for n in ns:
        a = torch.randn((n * 32, 128), device="cuda", dtype=torch.float32)
        ref = split_reduction_reference(a)
        for schedule in ("baseline", "static", "dynamic"):
            def call():
                return run_split_reduction(a, schedule=schedule, num_workers=num_workers)

            y, stats = call()
            max_error = float((y - ref).abs().max().item())
            kernel_ms, kernel_samples = cuda_event_median_ms(lambda: call()[0], warmup=warmup, iters=iters)
            wrapper_ms, wrapper_samples = wall_median_ms(lambda: call()[0], warmup=warmup, iters=iters)
            rows.append(
                BenchRow(
                    workload="split_reduction",
                    shape=f"n={n}",
                    scheduler=schedule,
                    kernel_ms=kernel_ms,
                    wrapper_ms=wrapper_ms,
                    max_error=max_error,
                    kernel_launches=int(stats["kernel_launches"]),
                    error_flag=int(stats["error_flag"]),
                    queue_push=int(stats["queue_push"]),
                    queue_pop=int(stats["queue_pop"]),
                    queue_max_depth=int(stats["queue_max_depth"]),
                )
            )
            print(
                f"split n={n} {schedule}: kernel median={kernel_ms:.4f} ms "
                f"p90={_p90(kernel_samples):.4f} ms wrapper median={median(wrapper_samples):.4f} ms "
                f"err={max_error:.3g}",
                flush=True,
            )
    return rows


def _make_topk(tokens: int, num_experts: int, pattern: str) -> torch.Tensor:
    if pattern == "random":
        return torch.randint(0, num_experts, (tokens, 2), device="cuda", dtype=torch.int64)
    if pattern == "uniform":
        vals = torch.arange(tokens * 2, device="cuda", dtype=torch.int64) % num_experts
        return vals.reshape(tokens, 2)
    if pattern == "skew":
        return torch.zeros((tokens, 2), device="cuda", dtype=torch.int64)
    raise ValueError(f"unsupported routing pattern: {pattern}")


def bench_moe(
    tokens: Iterable[int],
    *,
    patterns: Iterable[str] = ("random", "uniform", "skew"),
    warmup: int = 20,
    iters: int = 100,
    num_workers: int | None = None,
) -> list[BenchRow]:
    rows: list[BenchRow] = []
    num_experts = 8
    for t in tokens:
        x = torch.randn((t, 128), device="cuda", dtype=torch.float32)
        w1 = torch.randn((num_experts, 128, 256), device="cuda", dtype=torch.float32) * 0.02
        w2 = torch.randn((num_experts, 256, 128), device="cuda", dtype=torch.float32) * 0.02
        for pattern in patterns:
            topk = _make_topk(t, num_experts, pattern)
            routing = build_moe_routing_metadata(topk, num_experts=num_experts, block_t=16)
            ref = moe_reference(x, topk, w1, w2)
            for schedule in ("baseline", "static", "dynamic"):
                def call():
                    return run_moe(
                        x,
                        topk,
                        w1,
                        w2,
                        schedule=schedule,
                        num_workers=num_workers,
                        routing=routing,
                    )

                y, stats = call()
                max_error = float((y - ref).abs().max().item())
                kernel_ms, kernel_samples = cuda_event_median_ms(lambda: call()[0], warmup=warmup, iters=iters)
                wrapper_ms, wrapper_samples = wall_median_ms(lambda: call()[0], warmup=warmup, iters=iters)
                rows.append(
                    BenchRow(
                        workload="moe",
                        shape=f"T={t},routing={pattern},tiles={routing.num_tiles}",
                        scheduler=schedule,
                        kernel_ms=kernel_ms,
                        wrapper_ms=wrapper_ms,
                        max_error=max_error,
                        kernel_launches=int(stats["kernel_launches"]),
                        error_flag=int(stats["error_flag"]),
                        queue_push=int(stats["queue_push"]),
                        queue_pop=int(stats["queue_pop"]),
                        queue_max_depth=int(stats["queue_max_depth"]),
                    )
                )
                print(
                    f"moe T={t} {pattern} {schedule}: kernel median={kernel_ms:.4f} ms "
                    f"p90={_p90(kernel_samples):.4f} ms wrapper median={median(wrapper_samples):.4f} ms "
                    f"err={max_error:.3g} error_flag={stats['error_flag']}",
                    flush=True,
                )
    return rows


def write_csv(rows: list[BenchRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(BenchRow.__dataclass_fields__.keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row.as_dict())


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="ETC MVP microbenchmarks")
    parser.add_argument("--workload", choices=["split", "moe", "all"], default="all")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/etc_mvp.csv"))
    args = parser.parse_args(argv)

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for ETC MVP benchmarks")

    rows: list[BenchRow] = []
    if args.workload in {"split", "all"}:
        rows.extend(bench_split([1, 2, 7, 32, 128], warmup=args.warmup, iters=args.iters))
    if args.workload in {"moe", "all"}:
        rows.extend(bench_moe([1, 8, 32, 128, 512], warmup=args.warmup, iters=args.iters))
    write_csv(rows, args.output)
    print(f"wrote {args.output}")
    print(
        "Scope note: this benchmark validates Event Tensor scheduling mechanics with naive FP32 kernels; "
        "it does not reproduce the full compiler stack or paper-level absolute throughput."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
