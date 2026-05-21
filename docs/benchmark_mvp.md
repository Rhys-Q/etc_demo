# ETC MVP Benchmark Notes

Run:

```bash
PYTHONPATH=src python -m etc_mvp.benchmark --workload all --warmup 20 --iters 100
```

The output CSV records workload, shape, scheduler, CUDA-event kernel time, wrapper wall time,
correctness max error, kernel launch count, queue counters, and error flag.

Smoke results from the implementation environment:

| Workload | Shape | Scheduler | Kernel ms | Max error | Notes |
| --- | --- | --- | ---: | ---: | --- |
| split-reduction | n=128 | baseline | 0.0323 | 7.63e-06 | two CUDA kernels |
| split-reduction | n=128 | static | 0.1358 | 7.63e-06 | one megakernel |
| split-reduction | n=128 | dynamic | 0.6733 | 7.63e-06 | centralized queue overhead visible |
| MoE skew | T=512 | static | 6.6754 | 2.38e-07 | expert-owner placement exposes skew |
| MoE skew | T=512 | dynamic | 0.8556 | 2.38e-07 | ready queue balances skewed tiles |

Scope gap versus the paper:

- This repository validates Event Tensor counters, static persistent scheduling, dynamic ready-queue
  scheduling, dynamic shape, and runtime routing-dependent task triggers.
- The compute kernels are naive FP32 CUDA tiles, not CUTLASS/Triton/WGMMA kernels.
- The dynamic scheduler uses one centralized queue, not the paper's optimized distributed runtime.
- The Python IR selects fixed templates; it is not a TVM/MLIR compiler pass.
- Absolute throughput should not be compared to the paper. The useful signal is correctness,
  launch count, queue/debug behavior, and the static/dynamic trend on regular versus skewed routing.
