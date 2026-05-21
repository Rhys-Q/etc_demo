#pragma once

#include <cuda_runtime.h>
#include <stdint.h>

namespace etc_mvp {

constexpr int DEBUG_WAIT_ITERS = 0;
constexpr int DEBUG_NOTIFY_COUNT = 1;
constexpr int DEBUG_QUEUE_PUSH = 2;
constexpr int DEBUG_QUEUE_POP = 3;
constexpr int DEBUG_QUEUE_MAX_DEPTH = 4;
constexpr int DEBUG_COMPLETED_TASKS = 5;
constexpr int DEBUG_ERROR_FLAG = 6;
constexpr int DEBUG_UNDERFLOW_COUNT = 7;
constexpr int DEBUG_LAUNCHED_TASKS = 8;

constexpr int ERROR_NONE = 0;
constexpr int ERROR_QUEUE_OVERFLOW = 1;
constexpr int ERROR_COUNTER_UNDERFLOW = 2;
constexpr int ERROR_WAIT_TIMEOUT = 3;
constexpr int ERROR_INVALID_TASK = 4;
constexpr int ERROR_INVALID_EVENT = 5;

struct EventTensor {
  int32_t* counters;
  int64_t numel;
};

__device__ __forceinline__ void mark_error(int64_t* debug, int64_t code) {
  if (debug != nullptr) {
    atomicCAS(reinterpret_cast<unsigned long long*>(&debug[DEBUG_ERROR_FLAG]),
              static_cast<unsigned long long>(ERROR_NONE),
              static_cast<unsigned long long>(code));
  }
}

__device__ __forceinline__ bool notify(EventTensor event, int64_t idx, int64_t* debug) {
  if (idx < 0 || idx >= event.numel) {
    mark_error(debug, ERROR_INVALID_EVENT);
    return false;
  }
  __threadfence();
  int32_t old = atomicSub(&event.counters[idx], 1);
  if (debug != nullptr) {
    atomicAdd(reinterpret_cast<unsigned long long*>(&debug[DEBUG_NOTIFY_COUNT]),
              static_cast<unsigned long long>(1));
  }
  if (old <= 0) {
    atomicAdd(&event.counters[idx], 1);
    if (debug != nullptr) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&debug[DEBUG_UNDERFLOW_COUNT]),
                static_cast<unsigned long long>(1));
    }
    mark_error(debug, ERROR_COUNTER_UNDERFLOW);
    return false;
  }
  return old == 1;
}

__device__ __forceinline__ bool wait(EventTensor event,
                                     int64_t idx,
                                     int64_t* debug,
                                     int64_t max_iters) {
  if (idx < 0 || idx >= event.numel) {
    mark_error(debug, ERROR_INVALID_EVENT);
    return false;
  }
  int64_t iters = 0;
  while (atomicAdd(&event.counters[idx], 0) > 0) {
    ++iters;
    if ((iters & 0x3ff) == 0 && debug != nullptr) {
      atomicAdd(reinterpret_cast<unsigned long long*>(&debug[DEBUG_WAIT_ITERS]),
                static_cast<unsigned long long>(1024));
    }
    if (max_iters > 0 && iters >= max_iters) {
      mark_error(debug, ERROR_WAIT_TIMEOUT);
      return false;
    }
  }
  if ((iters & 0x3ff) != 0 && debug != nullptr) {
    atomicAdd(reinterpret_cast<unsigned long long*>(&debug[DEBUG_WAIT_ITERS]),
              static_cast<unsigned long long>(iters & 0x3ff));
  }
  __threadfence();
  return true;
}

__device__ __forceinline__ void record_completed(int64_t* completed, int64_t* debug) {
  atomicAdd(reinterpret_cast<unsigned long long*>(completed),
            static_cast<unsigned long long>(1));
  if (debug != nullptr) {
    atomicAdd(reinterpret_cast<unsigned long long*>(&debug[DEBUG_COMPLETED_TASKS]),
              static_cast<unsigned long long>(1));
  }
}

__device__ __forceinline__ void record_launched(int64_t* debug) {
  if (debug != nullptr) {
    atomicAdd(reinterpret_cast<unsigned long long*>(&debug[DEBUG_LAUNCHED_TASKS]),
              static_cast<unsigned long long>(1));
  }
}

}  // namespace etc_mvp
