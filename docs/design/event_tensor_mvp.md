# EventTensor 论文复现 MVP 设计方案

## 1. 背景与目标

论文 `paper/2604.13327v2.pdf` 提出的 Event Tensor Compiler (ETC) 目标是把多个 tiled operator 融合成一个 persistent megakernel，并用 Event Tensor 表达 operator tile 之间的细粒度依赖。它解决的核心问题有两个：

- 普通 kernel-by-kernel 或 CUDA Graph 执行仍然存在 kernel boundary，同一阶段内的全部 tile 完成后才进入下一阶段，无法表达 tile 级流水。
- LLM serving 中存在动态 batch、动态 token 数、MoE routing 等 shape-dependent 和 data-dependent 依赖，传统静态图或手写 megakernel 难以维护。

本 MVP 的目标不是复现完整 ETC 编译器或 Qwen3 serving 性能，而是实现一个能运行、能验证论文核心机制的最小闭环：

- Event Tensor 抽象：用计数器张量表示 tile 级依赖。
- Static scheduling：把 task queue 预先分配给 GPU worker，在 consumer 前执行 wait。
- Dynamic scheduling：GPU 端 ready queue 根据 event trigger 推送后继 task。
- Dynamic shape：同一个编译产物支持不同运行时 `n` 或 token 数。
- Data-dependent dependency：MoE routing metadata 在运行时决定 event update 和 task trigger。

MVP 成功标准：

- 两个 workload 的输出与 PyTorch reference 一致。
- megakernel 路径把多阶段计算放入一次 kernel launch。
- static/dynamic scheduler 都能工作，并在 workload 差异上体现合理趋势。
- 文档和 benchmark 明确说明与论文完整系统的范围差距。

## 2. 范围

### 2.1 In Scope

- 单 GPU CUDA C++ persistent kernel 原型。
- Python + PyTorch C++/CUDA extension 作为调用与测试入口。
- 一个最小 Python IR 描述 Event Tensor graph。
- 两个 workload：
  - split-reduction：复现论文 Figure 3 的细粒度依赖。
  - simplified MoE：复现论文 Figure 5 的 data-dependent dependency。
- correctness tests、microbenchmarks、debug counters。

### 2.2 Out of Scope

- 不实现完整 TVM/MLIR compiler pass。
- 不实现完整 LLM serving engine。
- 不集成 Qwen3、vLLM、SGLang。
- 不实现多 GPU Reduce-Scatter / All-Gather。
- 不使用 B200 特化 `multimem`、TMA、WGMMA 或 Blackwell 专用 PTX。
- 不承诺复现论文中的绝对性能数字。

## 3. 技术路线

默认实现栈：

- Python 负责 graph 描述、测试、benchmark 和 PyTorch reference。
- PyTorch C++/CUDA extension 负责导出 CUDA kernel。
- CUDA C++ 实现 Event Tensor runtime、static scheduler、dynamic scheduler。

选择理由：

- 当前仓库没有已有代码或编译器基础设施，直接引入 TVM/MLIR 会显著扩大范围。
- CUDA C++ extension 能最快验证 Event Tensor 的 wait/notify、persistent worker、ready queue 等核心机制。
- 后续如果要走完整编译器路线，可以把 Python IR 替换为 TVM Relax/TIR 或 MLIR dialect，保留 runtime 经验。

建议目录：

```text
docs/design/event_tensor_mvp.md
src/etc_mvp/
  __init__.py
  ir.py
  runtime.py
  benchmark.py
csrc/
  event_tensor_runtime.cuh
  static_scheduler.cuh
  dynamic_scheduler.cuh
  split_reduction.cu
  moe_mvp.cu
  bindings.cpp
tests/
  test_split_reduction.py
  test_moe_mvp.py
  test_schedulers.py
benchmarks/
  bench_split_reduction.py
  bench_moe_mvp.py
```

## 4. 核心抽象设计

### 4.1 Python IR

IR 只承担描述和选择 kernel template 的责任，不做通用代码生成。

核心对象：

- `TensorSpec`
  - 字段：`name`、`shape`、`dtype`、`device`。
  - shape 可以包含 symbol，例如 `("n*32", 128)`。
- `EventTensorSpec`
  - 字段：`name`、`shape`、`wait_count`、`dynamic_wait_count`。
  - 底层映射为 CUDA 中的 `int32* counters`。
- `TaskGrid`
  - 字段：`name`、`task_type`、`tile_num`、`args`、`in_edges`、`out_edges`。
  - `task_type` 用整数编码传入 CUDA dispatcher。
- `GraphModule`
  - 包含 task grids 和 event tensors。
  - 提供 `compile(schedule="static" | "dynamic", workload="split_reduction" | "moe")`。

边表达采用论文中的简化 notation：

- `"ij->i"`：task 坐标 `(i, j)` notify `E[i]`。
- `"i->i"`：task 坐标 `(i)` wait `E[i]`。
- `"i->topk[i, :]"`：运行时根据 token 的 top-k expert 更新多个 event。
- `"e->range(exp_indptr[e], exp_indptr[e+1])"`：运行时根据 expert 分组触发对应 token/tile task。

MVP 中 notation 不需要实现通用 parser。每个 workload 使用固定模板，由 Python IR 保存结构化元信息，CUDA kernel 中使用硬编码映射。

### 4.2 Event Tensor Runtime

Event Tensor 底层是 `int32` counter tensor。

CUDA 侧接口：

```cpp
struct EventTensor {
  int32_t* counters;
  int64_t numel;
};

__device__ bool notify(EventTensor event, int64_t idx);
__device__ void wait(EventTensor event, int64_t idx);
```

语义：

- 初始化：每个 event counter 设置为 `wait_count`。
- `notify`：执行 `atomicSub(&counter[idx], 1)`。
- 如果 `notify` 让 counter 从 `1` 变成 `0`，返回 `true`，表示 event triggered。
- `wait`：循环读取 counter，直到值为 `0`。

内存可见性：

- producer 写入数据后再 `notify`。
- `notify` 前使用 `__threadfence()`，确保全局写入对后续 consumer 可见。
- consumer `wait` 结束后再读取 producer 输出。

Debug 机制：

- `debug_wait_iters`：统计 spin-wait 次数。
- `error_flag`：记录 queue overflow、非法 task、counter underflow。
- debug 模式可设置最大 wait loop，超过阈值写 error flag，避免静默死锁。

## 5. 调度设计

### 5.1 Worker 模型

MVP 使用 CUDA block 作为 persistent worker。每个 worker 近似论文中的 SM worker，但不强制绑定真实 SM。

kernel launch 形态：

```text
gridDim.x = num_workers
blockDim.x = 128 或 256
```

每个 worker 循环执行 task。task 内部可以由一个 block 协作完成 tile 级计算。

### 5.2 Static Scheduler

Static scheduler 复现论文 §3.1 的核心思想：host 端预先生成 task queue，kernel 内 worker 按固定队列顺序执行。

Host 端生成：

- `TaskDesc[] static_tasks`
  - `task_type`
  - `i`
  - `j`
  - `extra`
- `worker_offsets[num_workers + 1]`
  - 每个 worker 的 task slice。

调度策略：

- split-reduction：
  - round-robin 分配 partial tasks。
  - final tasks 放在对应 worker 后半段，执行前 wait `E[i]`。
- MoE：
  - static 版本按 expert/tile 顺序分配。
  - 对 routing skew 不做负载均衡，用于和 dynamic scheduler 对比。

执行流程：

```text
for task in my_static_queue:
  if task has in_edges:
    wait(event)
  run tile function
  if task has out_edges:
    triggered = notify(event)
```

适用预期：

- regular workload 上 overhead 较低。
- data-dependent 或 routing skew 场景可能出现 worker idle。

### 5.3 Dynamic Scheduler

Dynamic scheduler 复现论文 §3.2 的核心思想：GPU 端 ready queue 存放可执行 task，event trigger 后推送 consumer。

数据结构：

```cpp
struct TaskDesc {
  int32_t task_type;
  int32_t i;
  int32_t j;
  int32_t extra;
};

struct DeviceQueue {
  TaskDesc* tasks;
  int32_t capacity;
  int32_t head;
  int32_t tail;
};
```

接口：

- `push_task(queue, task)`
  - `atomicAdd(&tail, 1)` 获取写入位置。
  - 超过 capacity 写 `error_flag`。
- `pop_task(queue, &task)`
  - 使用 `atomicAdd(&head, 1)` 获取读取位置。
  - 如果 `head >= tail`，说明当前无任务。

终止条件：

- 全局 `completed_tasks` 计数。
- 每个 task 完成后 `atomicAdd(&completed_tasks, 1)`。
- 当 `completed_tasks == total_tasks` 时所有 worker 退出。

初始 ready tasks：

- split-reduction：所有 partial tasks 初始入队，final tasks 等 `E[i]` trigger 后入队。
- MoE：第一阶段 group GEMM tasks 初始入队，第二阶段 tasks 由 event trigger 后入队。

MVP 不实现 Appendix E early-push。后续优化可以在 producer 被分派时提前 push consumer，并在 consumer 开始时 wait event。

## 6. Workload A: Split Reduction

### 6.1 目标

复现论文 Figure 3。验证一个 row block 的 final reduction 不需要等待全部 partial reduction，只需要等待对应 `E[i]`。

### 6.2 输入输出

输入：

- `A: [n * 32, 128]`, FP32。

中间：

- `B: [n * 32, 4]`, FP32。
- `E: [n]`, int32，`wait_count = 4`。

输出：

- `C: [n * 32]`, FP32。

动态 shape：

- `n` 是运行时参数。
- 同一 extension 编译产物支持多个 `n`。

### 6.3 Task 定义

`partial_sum(i, j)`：

- tile 坐标：`i in [0, n)`，`j in [0, 4)`。
- 处理 32 行、32 列。
- 写 `B[row, j]`。
- 完成后 notify `E[i]`。

`final_sum(i)`：

- tile 坐标：`i in [0, n)`。
- 等待 `E[i] == 0`。
- 对每行累加 `B[row, 0:4]`。
- 写 `C[row]`。

### 6.4 Baseline

- PyTorch reference：`torch.sum(A, dim=1)`。
- Multi-kernel CUDA baseline：
  - kernel 1：计算 `B`。
  - kernel 2：计算 `C`。
- Static megakernel。
- Dynamic megakernel。

### 6.5 验收标准

- `n = 1, 2, 7, 32, 128` correctness 通过。
- absolute error <= `1e-4`。
- static 和 dynamic 输出一致。
- megakernel 路径只发起一次核心 CUDA kernel launch。

## 7. Workload B: Simplified Data-Dependent MoE

### 7.1 目标

复现论文 Figure 5 的核心行为：routing metadata 在运行时决定哪些 expert/tile task 依赖哪些前置 task。

MVP 只验证 data-dependent Event Tensor 和 dynamic scheduler，不追求高性能 MoE kernel。

### 7.2 默认参数

- `T in {1, 8, 32, 128, 512}`：token 数。
- `H = 128`：hidden size。
- `I = 256`：intermediate size。
- `E = 8`：expert 数。
- `K = 2`：top-k。
- dtype：FP32。
- tile token block：`BLOCK_T = 16`。

### 7.3 输入输出

输入：

- `X: [T, H]`
- `topk: [T, K]`
- `expert_weight_1: [E, H, I]`
- `expert_weight_2: [E, I, H]`
- `sorted_token_ids`
- `exp_indptr: [E + 1]`

中间：

- `Hidden: [T * K, I]`
- `E_moe: [num_group_tiles]`

输出：

- `Y: [T, H]`

### 7.4 Routing Metadata

MVP 中 routing metadata 由 Python/PyTorch 预处理生成：

- 根据 `topk` 展开 token-expert pairs。
- 按 expert 排序，得到 `sorted_token_ids`。
- 构造 `exp_indptr`，表示每个 expert 的 pair 区间。

这样可以把注意力集中在 Event Tensor 和 scheduler，而不是 routing kernel。

### 7.5 Task 定义

`group_gemm_1(expert_id, tile_id)`：

- 处理某个 expert 的一段 routed tokens。
- 读取 `X[token, :]` 和 `expert_weight_1[expert_id]`。
- 写 `Hidden[pair, :]`。
- notify `E_moe[group_tile_id]`。

`group_gemm_2(expert_id, tile_id)`：

- 等待 `E_moe[group_tile_id]`。
- 读取 `Hidden[pair, :]` 和 `expert_weight_2[expert_id]`。
- scatter-add 到 `Y[token, :]`。

激活函数：

- MVP 使用 ReLU 或 SiLU。
- 可以融合在 `group_gemm_1` 写 `Hidden` 前后。

### 7.6 调度策略

Static：

- host 端按 expert 和 tile 顺序生成所有 task。
- 第二阶段 task 放在队列后半段，执行前 wait。
- routing skew 时可能出现某些 worker 任务过重。

Dynamic：

- 所有 `group_gemm_1` task 初始入队。
- `group_gemm_1` 完成后 notify。
- event trigger 后 push 对应 `group_gemm_2` task。
- worker 空闲后继续 pop ready task，实现负载均衡。

### 7.7 Baseline

- PyTorch reference：
  - 用循环或 batched matmul 实现 MoE。
- Multi-kernel CUDA baseline：
  - kernel 1：group GEMM 1。
  - kernel 2：activation。
  - kernel 3：group GEMM 2 + scatter。
- Static megakernel。
- Dynamic megakernel。

### 7.8 验收标准

- random routing correctness 通过。
- uniform routing correctness 通过。
- skew routing correctness 通过：所有 token 都路由到同一个 expert。
- absolute error <= `1e-3`。
- dynamic scheduler 在 skew routing 中不死锁、不溢出，并能给出 queue/debug 统计。

## 8. Benchmark 方案

### 8.1 计时方法

- 使用 CUDA events 统计 kernel elapsed time。
- 每个 case warmup 20 次，正式测量 100 次。
- 输出 median、p50、p90。
- PyTorch reference 需要 `torch.cuda.synchronize()`。

### 8.2 指标

必须记录：

- workload name。
- shape 参数。
- scheduler 类型。
- kernel time。
- wrapper end-to-end time。
- correctness max error。
- kernel launch count。

建议记录：

- event notify 次数。
- event wait spin 次数。
- queue push/pop 次数。
- queue max depth。
- error flag。

### 8.3 预期趋势

split-reduction：

- static megakernel overhead 应小于 dynamic megakernel。
- megakernel launch count 少于 multi-kernel baseline。
- 小 `n` 时 launch overhead 优势更明显。

MoE：

- uniform routing 下 static 和 dynamic 差距可能不大。
- skew routing 下 dynamic scheduler 应减少 worker idle，表现不差于 static。
- 如果 dynamic queue overhead 掩盖收益，结果中必须解释瓶颈来自 centralized queue 和小矩阵 GEMM。

## 9. 测试方案

### 9.1 Unit Tests

`test_event_tensor_runtime`：

- counter 初始化正确。
- `notify` 到 0 返回 triggered。
- counter 不应 underflow。

`test_static_scheduler`：

- worker offsets 覆盖所有 task。
- task 不重复、不遗漏。

`test_dynamic_scheduler`：

- push/pop 顺序满足至少一次消费。
- queue overflow 会设置 error flag。
- completed task 数正确。

### 9.2 Correctness Tests

Split-reduction：

- `n = 1, 2, 7, 32, 128`。
- static/dynamic/multi-kernel 输出均对齐 PyTorch。

MoE：

- `T = 1, 8, 32, 128, 512`。
- routing pattern：
  - random。
  - uniform。
  - all-to-one expert。
  - empty expert 存在的情况。

### 9.3 CUDA Debug Tests

推荐在小 shape 上运行：

```bash
compute-sanitizer --tool memcheck pytest tests/test_split_reduction.py
compute-sanitizer --tool racecheck pytest tests/test_schedulers.py
```

若 racecheck 对 intentional atomics 报告噪声，需要在结果中区分真实数据竞争和 atomic synchronization。

## 10. 实施里程碑

### Milestone 1: 设计文档

产出：

- `docs/design/event_tensor_mvp.md`

验收：

- 范围清楚。
- workload、API、runtime、scheduler、测试标准完整。
- 可以直接交给工程实现。

### Milestone 2: Split Reduction Static

产出：

- Event Tensor counter runtime。
- split-reduction static megakernel。
- PyTorch reference 和 correctness test。

验收：

- 多个 `n` 通过 correctness。
- 单次 megakernel launch 完成两阶段计算。

### Milestone 3: Split Reduction Dynamic

产出：

- centralized device ready queue。
- split-reduction dynamic megakernel。
- queue debug counters。

验收：

- dynamic 输出与 static 一致。
- queue overflow 和 deadlock 有 error reporting。

### Milestone 4: Simplified MoE

产出：

- routing metadata 预处理。
- simplified MoE static/dynamic megakernel。
- MoE correctness tests。

验收：

- random/uniform/skew routing 全部通过。
- dynamic scheduler 能处理 data-dependent task trigger。

### Milestone 5: Benchmark Report

产出：

- benchmark 脚本。
- 结果表格。
- 与论文范围差距说明。

验收：

- 至少包含 split-reduction 和 MoE 的 static/dynamic/multi-kernel 对比。
- 明确说明性能趋势是否符合预期。

## 11. 风险与规避

### Deadlock

风险：

- consumer task 被调度，但 producer task 永远没有执行。
- event wait_count 设置错误。

规避：

- host 端构图时检查每个 event 的 producer 数。
- debug 模式中 wait 超过阈值写 error flag。
- split-reduction 先从固定小 shape 开始验证。

### Queue Overflow

风险：

- dynamic scheduler ready queue 容量不足。

规避：

- queue capacity 设置为 `total_tasks * 2`。
- overflow 时写 error flag，并让 kernel 尽快退出。

### Memory Visibility

风险：

- consumer 看到 event 已触发，但读取不到 producer 写入。

规避：

- producer 写完输出后执行 `__threadfence()` 再 notify。
- consumer wait 后再读取。

### Race on MoE Scatter

风险：

- 多个 expert 输出写回同一个 token。

规避：

- MVP FP32 使用 `atomicAdd` scatter-add。
- correctness 先用小 shape 对齐 PyTorch。

### 性能收益不明显

风险：

- 小矩阵 naive GEMM 太慢，调度收益被算子实现掩盖。
- centralized queue 带来额外 overhead。

规避：

- benchmark 报告中区分机制验证和性能优化。
- 保留后续优化路径：CUTLASS/Triton GEMM、per-SM queue、early-push。

## 12. 后续扩展

MVP 通过后，可以按以下顺序扩展：

1. 用 CUTLASS 或 Triton 替换 naive GEMM tile。
2. 实现 Appendix E early-push，减少 dynamic scheduler critical-path overhead。
3. 为 static scheduler 增加更好的 topological schedule 和 workload-aware placement。
4. 把 Python IR 替换为真正的 compiler pass。
5. 增加 GEMM + Reduce-Scatter / All-Gather + GEMM 多 GPU实验。
6. 集成到一个小型 transformer decoding layer，验证 attention、MLP、norm、RoPE 的跨 operator pipeline。

## 13. 默认假设

- 单 GPU。
- FP32 correctness 优先。
- CUDA block 近似 persistent worker，不强绑定 SM。
- routing metadata 由 PyTorch 预处理生成。
- MVP 关注机制复现和趋势验证，不追求论文完整性能。
- 如果目标机器没有 NVIDIA GPU，仍可完成 Python IR 和 reference tests，但 CUDA correctness/benchmark 需要 GPU 环境。
