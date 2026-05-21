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

constexpr int TASK_SPLIT_PARTIAL = 0;
constexpr int TASK_SPLIT_FINAL = 1;
constexpr int SPLIT_DEBUG_SIZE = 16;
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

void build_split_static_plan(int32_t n,
                             int32_t num_workers,
                             std::vector<TaskDesc>* tasks,
                             std::vector<int32_t>* offsets) {
  std::vector<std::vector<TaskDesc>> buckets(num_workers);
  for (int32_t i = 0; i < n; ++i) {
    for (int32_t j = 0; j < 4; ++j) {
      int32_t owner = (i * 4 + j) % num_workers;
      buckets[owner].push_back(TaskDesc{TASK_SPLIT_PARTIAL, i, j, 0});
    }
  }
  for (int32_t i = 0; i < n; ++i) {
    buckets[i % num_workers].push_back(TaskDesc{TASK_SPLIT_FINAL, i, 0, 0});
  }
  offsets->clear();
  tasks->clear();
  offsets->push_back(0);
  for (const auto& bucket : buckets) {
    tasks->insert(tasks->end(), bucket.begin(), bucket.end());
    offsets->push_back(static_cast<int32_t>(tasks->size()));
  }
}

void build_split_initial_tasks(int32_t n, std::vector<TaskDesc>* tasks) {
  tasks->clear();
  tasks->reserve(static_cast<size_t>(n) * 4);
  for (int32_t i = 0; i < n; ++i) {
    for (int32_t j = 0; j < 4; ++j) {
      tasks->push_back(TaskDesc{TASK_SPLIT_PARTIAL, i, j, 0});
    }
  }
}

__device__ void split_partial_tile(const float* a, float* b, int32_t n, int32_t i, int32_t j) {
  (void)n;
  for (int32_t row = threadIdx.x; row < 32; row += blockDim.x) {
    float sum = 0.0f;
    int32_t global_row = i * 32 + row;
    int32_t col_start = j * 32;
    const float* row_ptr = a + static_cast<int64_t>(global_row) * 128;
    for (int32_t col = 0; col < 32; ++col) {
      sum += row_ptr[col_start + col];
    }
    b[static_cast<int64_t>(global_row) * 4 + j] = sum;
  }
}

__device__ void split_final_tile(const float* b, float* c, int32_t n, int32_t i) {
  (void)n;
  for (int32_t row = threadIdx.x; row < 32; row += blockDim.x) {
    int32_t global_row = i * 32 + row;
    const float* row_ptr = b + static_cast<int64_t>(global_row) * 4;
    c[global_row] = row_ptr[0] + row_ptr[1] + row_ptr[2] + row_ptr[3];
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

__global__ void split_static_kernel(const float* a,
                                    float* b,
                                    float* c,
                                    EventTensor event,
                                    const int32_t* tasks,
                                    const int32_t* offsets,
                                    int32_t n,
                                    int64_t* debug) {
  int32_t worker = blockIdx.x;
  int32_t start = offsets[worker];
  int32_t end = offsets[worker + 1];
  for (int32_t pos = start; pos < end; ++pos) {
    TaskDesc task = load_task(tasks, pos);
    if (threadIdx.x == 0) {
      record_launched(debug);
    }
    if (task.task_type == TASK_SPLIT_PARTIAL) {
      split_partial_tile(a, b, n, task.i, task.j);
      __syncthreads();
      block_notify(event, task.i, debug);
    } else if (task.task_type == TASK_SPLIT_FINAL) {
      if (block_wait(event, task.i, debug)) {
        split_final_tile(b, c, n, task.i);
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

__global__ void split_dynamic_kernel(const float* a,
                                     float* b,
                                     float* c,
                                     EventTensor event,
                                     DeviceQueue queue,
                                     int64_t total_tasks,
                                     int64_t* completed,
                                     int32_t n,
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
    if (task.task_type == TASK_SPLIT_PARTIAL) {
      split_partial_tile(a, b, n, task.i, task.j);
      __syncthreads();
      bool triggered = block_notify(event, task.i, debug);
      if (threadIdx.x == 0 && triggered) {
        push_task(queue, TaskDesc{TASK_SPLIT_FINAL, task.i, 0, 0}, debug);
      }
    } else if (task.task_type == TASK_SPLIT_FINAL) {
      if (block_wait(event, task.i, debug)) {
        split_final_tile(b, c, n, task.i);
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

__global__ void split_partial_kernel(const float* a, float* b, EventTensor event, int32_t n, int64_t* debug) {
  int32_t tile = blockIdx.x;
  int32_t i = tile / 4;
  int32_t j = tile % 4;
  split_partial_tile(a, b, n, i, j);
  __syncthreads();
  block_notify(event, i, debug);
  if (threadIdx.x == 0 && debug != nullptr) {
    atomicAdd(reinterpret_cast<unsigned long long*>(&debug[DEBUG_COMPLETED_TASKS]),
              static_cast<unsigned long long>(1));
    record_launched(debug);
  }
}

__global__ void split_final_kernel(const float* b, float* c, EventTensor event, int32_t n, int64_t* debug) {
  int32_t i = blockIdx.x;
  if (block_wait(event, i, debug)) {
    split_final_tile(b, c, n, i);
  }
  if (threadIdx.x == 0 && debug != nullptr) {
    atomicAdd(reinterpret_cast<unsigned long long*>(&debug[DEBUG_COMPLETED_TASKS]),
              static_cast<unsigned long long>(1));
    record_launched(debug);
  }
}

__global__ void event_selftest_kernel(int32_t* counters, int32_t* out, int64_t* debug) {
  if (threadIdx.x == 0) {
    EventTensor event{counters, 1};
    counters[0] = 2;
    bool first = notify(event, 0, debug);
    bool second = notify(event, 0, debug);
    bool third = notify(event, 0, debug);
    (void)third;
    out[0] = counters[0];
    out[1] = first ? 1 : 0;
    out[2] = second ? 1 : 0;
    out[3] = debug[DEBUG_ERROR_FLAG] == ERROR_COUNTER_UNDERFLOW ? 1 : 0;
  }
}

__global__ void queue_selftest_kernel(int32_t* out, int32_t* task_storage, int32_t* state, int32_t capacity, int64_t* debug) {
  if (threadIdx.x == 0) {
    DeviceQueue queue{reinterpret_cast<TaskDesc*>(task_storage), capacity, &state[0], &state[1], &state[2]};
    TaskDesc a{7, 1, 2, 3};
    TaskDesc b{8, 4, 5, 6};
    TaskDesc popped{0, 0, 0, 0};
    bool push_a = push_task(queue, a, debug);
    bool push_b = push_task(queue, b, debug);
    bool pop_a = pop_task(queue, &popped, debug);
    out[0] = (push_a ? 1 : 0) + (push_b ? 1 : 0);
    out[1] = pop_a ? 1 : 0;
    out[2] = debug[DEBUG_ERROR_FLAG] == ERROR_QUEUE_OVERFLOW ? 1 : 0;
    out[3] = popped.task_type;
  }
}

}  // namespace

std::vector<torch::Tensor> split_reduction(torch::Tensor a,
                                           int64_t schedule,
                                           int64_t num_workers,
                                           bool debug_enabled) {
  TORCH_CHECK(a.is_cuda(), "A must be CUDA");
  TORCH_CHECK(a.dtype() == torch::kFloat32, "A must be float32");
  TORCH_CHECK(a.dim() == 2 && a.size(1) == 128 && a.size(0) % 32 == 0,
              "A must have shape [n * 32, 128]");
  TORCH_CHECK(num_workers > 0, "num_workers must be positive");
  a = a.contiguous();
  const int32_t n = static_cast<int32_t>(a.size(0) / 32);
  auto fopts = a.options();
  auto iopts = torch::TensorOptions().dtype(torch::kInt32).device(a.device());
  auto debug_opts = torch::TensorOptions().dtype(torch::kInt64).device(a.device());
  torch::Tensor b = torch::empty({a.size(0), 4}, fopts);
  torch::Tensor c = torch::empty({a.size(0)}, fopts);
  torch::Tensor events = torch::full({n}, 4, iopts);
  torch::Tensor debug = torch::zeros({SPLIT_DEBUG_SIZE}, debug_opts);
  int64_t* debug_ptr = debug_enabled ? debug.data_ptr<int64_t>() : nullptr;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  dim3 block(128);
  if (schedule == 0) {
    std::vector<TaskDesc> host_tasks;
    std::vector<int32_t> host_offsets;
    build_split_static_plan(n, static_cast<int32_t>(num_workers), &host_tasks, &host_offsets);
    torch::Tensor tasks = make_task_tensor(host_tasks, a.device());
    torch::Tensor offsets = make_offset_tensor(host_offsets, a.device());
    split_static_kernel<<<static_cast<unsigned int>(num_workers), block, 0, stream>>>(
        a.data_ptr<float>(),
        b.data_ptr<float>(),
        c.data_ptr<float>(),
        EventTensor{events.data_ptr<int32_t>(), events.numel()},
        tasks.data_ptr<int32_t>(),
        offsets.data_ptr<int32_t>(),
        n,
        debug_ptr);
  } else if (schedule == 1) {
    std::vector<TaskDesc> initial;
    build_split_initial_tasks(n, &initial);
    int64_t total_tasks = static_cast<int64_t>(n) * 5;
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
    split_dynamic_kernel<<<static_cast<unsigned int>(num_workers), block, 0, stream>>>(
        a.data_ptr<float>(),
        b.data_ptr<float>(),
        c.data_ptr<float>(),
        EventTensor{events.data_ptr<int32_t>(), events.numel()},
        queue,
        total_tasks,
        completed.data_ptr<int64_t>(),
        n,
        debug_ptr);
  } else if (schedule == 2) {
    split_partial_kernel<<<static_cast<unsigned int>(n * 4), block, 0, stream>>>(
        a.data_ptr<float>(),
        b.data_ptr<float>(),
        EventTensor{events.data_ptr<int32_t>(), events.numel()},
        n,
        debug_ptr);
    split_final_kernel<<<static_cast<unsigned int>(n), block, 0, stream>>>(
        b.data_ptr<float>(),
        c.data_ptr<float>(),
        EventTensor{events.data_ptr<int32_t>(), events.numel()},
        n,
        debug_ptr);
  } else {
    TORCH_CHECK(false, "unsupported split_reduction schedule");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {c, b, events, debug};
}

torch::Tensor event_tensor_selftest() {
  auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
  auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
  auto counters = torch::empty({1}, opts_i32);
  auto out = torch::zeros({4}, opts_i32);
  auto debug = torch::zeros({SPLIT_DEBUG_SIZE}, opts_i64);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  event_selftest_kernel<<<1, 1, 0, stream>>>(counters.data_ptr<int32_t>(), out.data_ptr<int32_t>(), debug.data_ptr<int64_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

torch::Tensor dynamic_queue_selftest(int64_t capacity_in) {
  TORCH_CHECK(capacity_in > 0, "capacity must be positive");
  int32_t capacity = static_cast<int32_t>(capacity_in);
  auto opts_i32 = torch::TensorOptions().dtype(torch::kInt32).device(torch::kCUDA);
  auto opts_i64 = torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA);
  auto task_storage = torch::empty({capacity, 4}, opts_i32);
  auto state = torch::zeros({3}, opts_i32);
  auto out = torch::zeros({4}, opts_i32);
  auto debug = torch::zeros({SPLIT_DEBUG_SIZE}, opts_i64);
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  queue_selftest_kernel<<<1, 1, 0, stream>>>(
      out.data_ptr<int32_t>(),
      task_storage.data_ptr<int32_t>(),
      state.data_ptr<int32_t>(),
      capacity,
      debug.data_ptr<int64_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

}  // namespace etc_mvp
