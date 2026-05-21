#pragma once

#include "event_tensor_runtime.cuh"

namespace etc_mvp {

struct TaskDesc {
  int32_t task_type;
  int32_t i;
  int32_t j;
  int32_t extra;
};

struct DeviceQueue {
  TaskDesc* tasks;
  int32_t capacity;
  int32_t* head;
  int32_t* tail;
  int32_t* lock;
};

__device__ __forceinline__ void update_max_depth(DeviceQueue queue, int64_t* debug) {
  if (debug == nullptr) {
    return;
  }
  int32_t depth = atomicAdd(queue.tail, 0) - atomicAdd(queue.head, 0);
  if (depth < 0) {
    depth = 0;
  }
  atomicMax(reinterpret_cast<unsigned long long*>(&debug[DEBUG_QUEUE_MAX_DEPTH]),
            static_cast<unsigned long long>(depth));
}

__device__ __forceinline__ void queue_lock(DeviceQueue queue) {
  while (atomicCAS(queue.lock, 0, 1) != 0) {
    __nanosleep(32);
  }
}

__device__ __forceinline__ void queue_unlock(DeviceQueue queue) {
  __threadfence();
  atomicExch(queue.lock, 0);
}

__device__ __forceinline__ bool push_task(DeviceQueue queue, TaskDesc task, int64_t* debug) {
  queue_lock(queue);
  int32_t pos = *queue.tail;
  if (pos >= queue.capacity) {
    mark_error(debug, ERROR_QUEUE_OVERFLOW);
    queue_unlock(queue);
    return false;
  }
  queue.tasks[pos] = task;
  __threadfence();
  *queue.tail = pos + 1;
  if (debug != nullptr) {
    atomicAdd(reinterpret_cast<unsigned long long*>(&debug[DEBUG_QUEUE_PUSH]),
              static_cast<unsigned long long>(1));
  }
  update_max_depth(queue, debug);
  queue_unlock(queue);
  return true;
}

__device__ __forceinline__ bool pop_task(DeviceQueue queue, TaskDesc* task, int64_t* debug) {
  queue_lock(queue);
  int32_t h = *queue.head;
  int32_t t = *queue.tail;
  if (h >= t) {
    queue_unlock(queue);
    return false;
  }
  *task = queue.tasks[h];
  *queue.head = h + 1;
  if (debug != nullptr) {
    atomicAdd(reinterpret_cast<unsigned long long*>(&debug[DEBUG_QUEUE_POP]),
              static_cast<unsigned long long>(1));
  }
  queue_unlock(queue);
  return true;
}

}  // namespace etc_mvp
