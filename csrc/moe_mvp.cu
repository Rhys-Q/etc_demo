#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "dynamic_scheduler.cuh"
#include "event_tensor_runtime.cuh"
#include "static_scheduler.cuh"

namespace etc_mvp {
namespace {

constexpr int TASK_MOE_GEMM1 = 2;
constexpr int TASK_MOE_GEMM2 = 3;
constexpr int MOE_DEBUG_SIZE = 16;
constexpr int64_t WAIT_TIMEOUT = 1LL << 34;

void check_cuda(cudaError_t err) {
  if (err != cudaSuccess) {
    throw std::runtime_error(cudaGetErrorString(err));
  }
}

torch::Tensor make_task_tensor(const std::vector<TaskDesc>& tasks, torch::Device device) {
  auto options = torch::TensorOptions().dtype(torch::kInt32).device(device);
  auto out = torch::empty({static_cast<int64_t>(tasks.size()), 4}, options);
  if (!tasks.empty()) {
    check_cuda(cudaMemcpy(out.data_ptr<int32_t>(),
                          tasks.data(),
                          tasks.size() * sizeof(TaskDesc),
                          cudaMemcpyHostToDevice));
  }
  return out;
}

torch::Tensor make_offset_tensor(const std::vector<int32_t>& offsets, torch::Device device) {
  auto options = torch::TensorOptions().dtype(torch::kInt32).device(device);
  auto out = torch::empty({static_cast<int64_t>(offsets.size())}, options);
  if (!offsets.empty()) {
    check_cuda(cudaMemcpy(out.data_ptr<int32_t>(),
                          offsets.data(),
                          offsets.size() * sizeof(int32_t),
                          cudaMemcpyHostToDevice));
  }
  return out;
}

void build_moe_static_plan(const int32_t* tile_experts_host,
                           int32_t num_tiles,
                           int32_t num_workers,
                           std::vector<TaskDesc>* tasks,
                           std::vector<int32_t>* offsets) {
  std::vector<std::vector<TaskDesc>> buckets(num_workers);
  for (int32_t tile = 0; tile < num_tiles; ++tile) {
    int32_t expert = tile_experts_host[tile];
    buckets[expert % num_workers].push_back(TaskDesc{TASK_MOE_GEMM1, tile, expert, 0});
  }
  for (int32_t tile = 0; tile < num_tiles; ++tile) {
    int32_t expert = tile_experts_host[tile];
    buckets[expert % num_workers].push_back(TaskDesc{TASK_MOE_GEMM2, tile, expert, 0});
  }
  offsets->clear();
  tasks->clear();
  offsets->push_back(0);
  for (const auto& bucket : buckets) {
    tasks->insert(tasks->end(), bucket.begin(), bucket.end());
    offsets->push_back(static_cast<int32_t>(tasks->size()));
  }
}

void build_moe_initial_tasks(const int32_t* tile_experts_host,
                             int32_t num_tiles,
                             std::vector<TaskDesc>* tasks) {
  tasks->clear();
  tasks->reserve(num_tiles);
  for (int32_t tile = 0; tile < num_tiles; ++tile) {
    tasks->push_back(TaskDesc{TASK_MOE_GEMM1, tile, tile_experts_host[tile], 0});
  }
}

__device__ __forceinline__ float activate(float x, int32_t activation) {
  if (activation == 1) {
    return x / (1.0f + expf(-x));
  }
  return x > 0.0f ? x : 0.0f;
}

__device__ void moe_gemm1_tile(const float* x,
                               const int32_t* sorted_token_ids,
                               const int32_t* exp_indptr,
                               const int32_t* tile_experts,
                               const int32_t* tile_offsets,
                               const float* w1,
                               float* hidden,
                               int32_t tile_id,
                               int32_t block_t,
                               int32_t activation) {
  int32_t expert = tile_experts[tile_id];
  int32_t start = tile_offsets[tile_id];
  int32_t end = min(exp_indptr[expert + 1], start + block_t);
  int32_t elems = (end - start) * 256;
  for (int32_t linear = threadIdx.x; linear < elems; linear += blockDim.x) {
    int32_t pair_offset = linear / 256;
    int32_t col = linear % 256;
    int32_t pair = start + pair_offset;
    int32_t token = sorted_token_ids[pair];
    const float* x_row = x + static_cast<int64_t>(token) * 128;
    const float* w = w1 + static_cast<int64_t>(expert) * 128 * 256 + col;
    float acc = 0.0f;
    for (int32_t h = 0; h < 128; ++h) {
      acc += x_row[h] * w[static_cast<int64_t>(h) * 256];
    }
    hidden[static_cast<int64_t>(pair) * 256 + col] = activate(acc, activation);
  }
}

__device__ void moe_gemm2_tile(const int32_t* sorted_token_ids,
                               const int32_t* exp_indptr,
                               const int32_t* tile_experts,
                               const int32_t* tile_offsets,
                               const float* hidden,
                               const float* w2,
                               float* y,
                               int32_t tile_id,
                               int32_t block_t) {
  int32_t expert = tile_experts[tile_id];
  int32_t start = tile_offsets[tile_id];
  int32_t end = min(exp_indptr[expert + 1], start + block_t);
  int32_t elems = (end - start) * 128;
  for (int32_t linear = threadIdx.x; linear < elems; linear += blockDim.x) {
    int32_t pair_offset = linear / 128;
    int32_t out_col = linear % 128;
    int32_t pair = start + pair_offset;
    int32_t token = sorted_token_ids[pair];
    const float* hidden_row = hidden + static_cast<int64_t>(pair) * 256;
    const float* w = w2 + static_cast<int64_t>(expert) * 256 * 128 + out_col;
    float acc = 0.0f;
    for (int32_t i = 0; i < 256; ++i) {
      acc += hidden_row[i] * w[static_cast<int64_t>(i) * 128];
    }
    atomicAdd(y + static_cast<int64_t>(token) * 128 + out_col, acc);
  }
}

__device__ bool block_wait(EventTensor event, int32_t idx, int64_t* debug) {
  __shared__ int32_t ok;
  if (threadIdx.x == 0) {
    ok = wait(event, idx, debug, WAIT_TIMEOUT) ? 1 : 0;
  }
  __syncthreads();
  return ok != 0;
}

__device__ bool block_notify(EventTensor event, int32_t idx, int64_t* debug) {
  __shared__ int32_t triggered;
  if (threadIdx.x == 0) {
    triggered = notify(event, idx, debug) ? 1 : 0;
  }
  __syncthreads();
  return triggered != 0;
}

__global__ void moe_static_kernel(const float* x,
                                  const int32_t* sorted_token_ids,
                                  const int32_t* exp_indptr,
                                  const int32_t* tile_experts,
                                  const int32_t* tile_offsets,
                                  const float* w1,
                                  const float* w2,
                                  float* hidden,
                                  float* y,
                                  EventTensor event,
                                  const int32_t* tasks,
                                  const int32_t* offsets,
                                  int32_t block_t,
                                  int32_t activation,
                                  int64_t* debug) {
  int32_t worker = blockIdx.x;
  int32_t start = offsets[worker];
  int32_t end = offsets[worker + 1];
  for (int32_t pos = start; pos < end; ++pos) {
    TaskDesc task = load_task(tasks, pos);
    if (threadIdx.x == 0) {
      record_launched(debug);
    }
    if (task.task_type == TASK_MOE_GEMM1) {
      moe_gemm1_tile(x, sorted_token_ids, exp_indptr, tile_experts, tile_offsets, w1, hidden, task.i, block_t, activation);
      __syncthreads();
      block_notify(event, task.i, debug);
    } else if (task.task_type == TASK_MOE_GEMM2) {
      if (block_wait(event, task.i, debug)) {
        moe_gemm2_tile(sorted_token_ids, exp_indptr, tile_experts, tile_offsets, hidden, w2, y, task.i, block_t);
      }
    } else if (threadIdx.x == 0) {
      mark_error(debug, ERROR_INVALID_TASK);
    }
    __syncthreads();
    if (threadIdx.x == 0 && debug != nullptr) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&debug[DEBUG_COMPLETED_TASKS]),
                static_cast<unsigned long long>(1));
    }
    __syncthreads();
  }
}

__global__ void moe_dynamic_kernel(const float* x,
                                   const int32_t* sorted_token_ids,
                                   const int32_t* exp_indptr,
                                   const int32_t* tile_experts,
                                   const int32_t* tile_offsets,
                                   const float* w1,
                                   const float* w2,
                                   float* hidden,
                                   float* y,
                                   EventTensor event,
                                   DeviceQueue queue,
                                   int64_t total_tasks,
                                   int64_t* completed,
                                   int32_t block_t,
                                   int32_t activation,
                                   int64_t* debug) {
  while (true) {
    if (atomicAdd(reinterpret_cast<unsigned long long*>(completed),
                  static_cast<unsigned long long>(0)) >= static_cast<unsigned long long>(total_tasks)) {
      return;
    }
    if (debug != nullptr && atomicAdd(reinterpret_cast<unsigned long long*>(&debug[DEBUG_ERROR_FLAG]),
                                      static_cast<unsigned long long>(0)) != 0ULL) {
      return;
    }

    __shared__ TaskDesc task;
    __shared__ int32_t has_task;
    if (threadIdx.x == 0) {
      has_task = pop_task(queue, &task, debug) ? 1 : 0;
    }
    __syncthreads();
    if (!has_task) {
      __nanosleep(64);
      continue;
    }

    if (threadIdx.x == 0) {
      record_launched(debug);
    }
    if (task.task_type == TASK_MOE_GEMM1) {
      moe_gemm1_tile(x, sorted_token_ids, exp_indptr, tile_experts, tile_offsets, w1, hidden, task.i, block_t, activation);
      __syncthreads();
      bool triggered = block_notify(event, task.i, debug);
      if (threadIdx.x == 0 && triggered) {
        push_task(queue, TaskDesc{TASK_MOE_GEMM2, task.i, tile_experts[task.i], 0}, debug);
      }
    } else if (task.task_type == TASK_MOE_GEMM2) {
      if (block_wait(event, task.i, debug)) {
        moe_gemm2_tile(sorted_token_ids, exp_indptr, tile_experts, tile_offsets, hidden, w2, y, task.i, block_t);
      }
    } else if (threadIdx.x == 0) {
      mark_error(debug, ERROR_INVALID_TASK);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      record_completed(completed, debug);
    }
    __syncthreads();
  }
}

__global__ void moe_gemm1_kernel(const float* x,
                                 const int32_t* sorted_token_ids,
                                 const int32_t* exp_indptr,
                                 const int32_t* tile_experts,
                                 const int32_t* tile_offsets,
                                 const float* w1,
                                 float* hidden,
                                 EventTensor event,
                                 int32_t block_t,
                                 int32_t activation,
                                 int64_t* debug) {
  int32_t tile_id = blockIdx.x;
  moe_gemm1_tile(x, sorted_token_ids, exp_indptr, tile_experts, tile_offsets, w1, hidden, tile_id, block_t, activation);
  __syncthreads();
  block_notify(event, tile_id, debug);
  if (threadIdx.x == 0 && debug != nullptr) {
    atomicAdd(reinterpret_cast<unsigned long long*>(&debug[DEBUG_COMPLETED_TASKS]),
              static_cast<unsigned long long>(1));
    record_launched(debug);
  }
}

__global__ void moe_activation_barrier_kernel(float* hidden, int64_t numel, int64_t* debug) {
  for (int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       idx < numel;
       idx += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    hidden[idx] = hidden[idx];
  }
  if (blockIdx.x == 0 && threadIdx.x == 0 && debug != nullptr) {
    record_launched(debug);
  }
}

__global__ void moe_gemm2_kernel(const int32_t* sorted_token_ids,
                                 const int32_t* exp_indptr,
                                 const int32_t* tile_experts,
                                 const int32_t* tile_offsets,
                                 const float* hidden,
                                 const float* w2,
                                 float* y,
                                 EventTensor event,
                                 int32_t block_t,
                                 int64_t* debug) {
  int32_t tile_id = blockIdx.x;
  if (block_wait(event, tile_id, debug)) {
    moe_gemm2_tile(sorted_token_ids, exp_indptr, tile_experts, tile_offsets, hidden, w2, y, tile_id, block_t);
  }
  if (threadIdx.x == 0 && debug != nullptr) {
    atomicAdd(reinterpret_cast<unsigned long long*>(&debug[DEBUG_COMPLETED_TASKS]),
              static_cast<unsigned long long>(1));
    record_launched(debug);
  }
}

}  // namespace

std::vector<torch::Tensor> moe_mvp(torch::Tensor x,
                                   torch::Tensor sorted_token_ids,
                                   torch::Tensor exp_indptr,
                                   torch::Tensor tile_experts,
                                   torch::Tensor tile_offsets,
                                   torch::Tensor w1,
                                   torch::Tensor w2,
                                   int64_t schedule,
                                   int64_t num_workers,
                                   int64_t block_t,
                                   int64_t activation,
                                   bool debug_enabled) {
  TORCH_CHECK(x.is_cuda() && sorted_token_ids.is_cuda() && exp_indptr.is_cuda() &&
                  tile_experts.is_cuda() && tile_offsets.is_cuda() && w1.is_cuda() && w2.is_cuda(),
              "all MoE tensors must be CUDA tensors");
  TORCH_CHECK(x.dtype() == torch::kFloat32 && w1.dtype() == torch::kFloat32 && w2.dtype() == torch::kFloat32,
              "X, W1, and W2 must be float32");
  TORCH_CHECK(sorted_token_ids.dtype() == torch::kInt32 && exp_indptr.dtype() == torch::kInt32 &&
                  tile_experts.dtype() == torch::kInt32 && tile_offsets.dtype() == torch::kInt32,
              "routing metadata tensors must be int32");
  TORCH_CHECK(x.dim() == 2 && x.size(1) == 128, "X must have shape [T, 128]");
  TORCH_CHECK(w1.dim() == 3 && w1.size(1) == 128 && w1.size(2) == 256, "W1 must have shape [E, 128, 256]");
  TORCH_CHECK(w2.dim() == 3 && w2.size(0) == w1.size(0) && w2.size(1) == 256 && w2.size(2) == 128,
              "W2 must have shape [E, 256, 128]");
  TORCH_CHECK(exp_indptr.numel() == w1.size(0) + 1, "exp_indptr must have E + 1 elements");
  TORCH_CHECK(tile_experts.numel() == tile_offsets.numel(), "tile_experts and tile_offsets length mismatch");
  TORCH_CHECK(num_workers > 0, "num_workers must be positive");
  TORCH_CHECK(block_t > 0, "block_t must be positive");

  x = x.contiguous();
  w1 = w1.contiguous();
  w2 = w2.contiguous();
  sorted_token_ids = sorted_token_ids.contiguous();
  exp_indptr = exp_indptr.contiguous();
  tile_experts = tile_experts.contiguous();
  tile_offsets = tile_offsets.contiguous();

  const int32_t num_tiles = static_cast<int32_t>(tile_experts.numel());
  const int64_t num_pairs = sorted_token_ids.numel();
  auto fopts = x.options();
  auto iopts = torch::TensorOptions().dtype(torch::kInt32).device(x.device());
  auto debug_opts = torch::TensorOptions().dtype(torch::kInt64).device(x.device());
  torch::Tensor hidden = torch::empty({num_pairs, 256}, fopts);
  torch::Tensor y = torch::zeros({x.size(0), 128}, fopts);
  torch::Tensor events = torch::full({num_tiles}, 1, iopts);
  torch::Tensor debug = torch::zeros({MOE_DEBUG_SIZE}, debug_opts);
  int64_t* debug_ptr = debug_enabled ? debug.data_ptr<int64_t>() : nullptr;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  dim3 block(256);

  std::vector<int32_t> tile_experts_host(num_tiles);
  if (num_tiles > 0) {
    check_cuda(cudaMemcpyAsync(tile_experts_host.data(),
                               tile_experts.data_ptr<int32_t>(),
                               num_tiles * sizeof(int32_t),
                               cudaMemcpyDeviceToHost,
                               stream));
    check_cuda(cudaStreamSynchronize(stream));
  }

  if (schedule == 0) {
    std::vector<TaskDesc> host_tasks;
    std::vector<int32_t> host_offsets;
    build_moe_static_plan(tile_experts_host.data(),
                          num_tiles,
                          static_cast<int32_t>(num_workers),
                          &host_tasks,
                          &host_offsets);
    torch::Tensor tasks = make_task_tensor(host_tasks, x.device());
    torch::Tensor offsets = make_offset_tensor(host_offsets, x.device());
    moe_static_kernel<<<static_cast<unsigned int>(num_workers), block, 0, stream>>>(
        x.data_ptr<float>(),
        sorted_token_ids.data_ptr<int32_t>(),
        exp_indptr.data_ptr<int32_t>(),
        tile_experts.data_ptr<int32_t>(),
        tile_offsets.data_ptr<int32_t>(),
        w1.data_ptr<float>(),
        w2.data_ptr<float>(),
        hidden.data_ptr<float>(),
        y.data_ptr<float>(),
        EventTensor{events.data_ptr<int32_t>(), events.numel()},
        tasks.data_ptr<int32_t>(),
        offsets.data_ptr<int32_t>(),
        static_cast<int32_t>(block_t),
        static_cast<int32_t>(activation),
        debug_ptr);
  } else if (schedule == 1) {
    std::vector<TaskDesc> initial;
    build_moe_initial_tasks(tile_experts_host.data(), num_tiles, &initial);
    int64_t total_tasks = static_cast<int64_t>(num_tiles) * 2;
    int32_t capacity = static_cast<int32_t>(std::max<int64_t>(1, total_tasks * 2));
    auto tasks_raw = torch::empty({capacity, 4}, iopts);
    if (!initial.empty()) {
      check_cuda(cudaMemcpyAsync(tasks_raw.data_ptr<int32_t>(),
                                 initial.data(),
                                 initial.size() * sizeof(TaskDesc),
                                 cudaMemcpyHostToDevice,
                                 stream));
    }
    if (debug_enabled) {
      int64_t initial_pushes = static_cast<int64_t>(initial.size());
      check_cuda(cudaMemcpyAsync(debug.data_ptr<int64_t>() + DEBUG_QUEUE_PUSH,
                                 &initial_pushes,
                                 sizeof(int64_t),
                                 cudaMemcpyHostToDevice,
                                 stream));
      check_cuda(cudaMemcpyAsync(debug.data_ptr<int64_t>() + DEBUG_QUEUE_MAX_DEPTH,
                                 &initial_pushes,
                                 sizeof(int64_t),
                                 cudaMemcpyHostToDevice,
                                 stream));
    }
    auto queue_state = torch::empty({3}, iopts);
    int32_t state_host[3] = {0, static_cast<int32_t>(initial.size()), 0};
    check_cuda(cudaMemcpyAsync(queue_state.data_ptr<int32_t>(),
                               state_host,
                               sizeof(state_host),
                               cudaMemcpyHostToDevice,
                               stream));
    auto completed = torch::zeros({1}, debug_opts);
    DeviceQueue queue{reinterpret_cast<TaskDesc*>(tasks_raw.data_ptr<int32_t>()),
                      capacity,
                      queue_state.data_ptr<int32_t>(),
                      queue_state.data_ptr<int32_t>() + 1,
                      queue_state.data_ptr<int32_t>() + 2};
    moe_dynamic_kernel<<<static_cast<unsigned int>(num_workers), block, 0, stream>>>(
        x.data_ptr<float>(),
        sorted_token_ids.data_ptr<int32_t>(),
        exp_indptr.data_ptr<int32_t>(),
        tile_experts.data_ptr<int32_t>(),
        tile_offsets.data_ptr<int32_t>(),
        w1.data_ptr<float>(),
        w2.data_ptr<float>(),
        hidden.data_ptr<float>(),
        y.data_ptr<float>(),
        EventTensor{events.data_ptr<int32_t>(), events.numel()},
        queue,
        total_tasks,
        completed.data_ptr<int64_t>(),
        static_cast<int32_t>(block_t),
        static_cast<int32_t>(activation),
        debug_ptr);
  } else if (schedule == 2) {
    if (num_tiles > 0) {
      moe_gemm1_kernel<<<static_cast<unsigned int>(num_tiles), block, 0, stream>>>(
          x.data_ptr<float>(),
          sorted_token_ids.data_ptr<int32_t>(),
          exp_indptr.data_ptr<int32_t>(),
          tile_experts.data_ptr<int32_t>(),
          tile_offsets.data_ptr<int32_t>(),
          w1.data_ptr<float>(),
          hidden.data_ptr<float>(),
          EventTensor{events.data_ptr<int32_t>(), events.numel()},
          static_cast<int32_t>(block_t),
          static_cast<int32_t>(activation),
          debug_ptr);
      int64_t hidden_elems = hidden.numel();
      int32_t barrier_blocks = static_cast<int32_t>(std::max<int64_t>(1, std::min<int64_t>(1024, (hidden_elems + 255) / 256)));
      moe_activation_barrier_kernel<<<barrier_blocks, block, 0, stream>>>(
          hidden.data_ptr<float>(),
          hidden_elems,
          debug_ptr);
      moe_gemm2_kernel<<<static_cast<unsigned int>(num_tiles), block, 0, stream>>>(
          sorted_token_ids.data_ptr<int32_t>(),
          exp_indptr.data_ptr<int32_t>(),
          tile_experts.data_ptr<int32_t>(),
          tile_offsets.data_ptr<int32_t>(),
          hidden.data_ptr<float>(),
          w2.data_ptr<float>(),
          y.data_ptr<float>(),
          EventTensor{events.data_ptr<int32_t>(), events.numel()},
          static_cast<int32_t>(block_t),
          debug_ptr);
    }
  } else {
    TORCH_CHECK(false, "unsupported MoE schedule");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {y, hidden, events, debug};
}

}  // namespace etc_mvp
