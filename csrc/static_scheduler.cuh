#pragma once

#include "dynamic_scheduler.cuh"

namespace etc_mvp {

__device__ __forceinline__ TaskDesc load_task(const int32_t* tasks, int32_t index) {
  TaskDesc task;
  task.task_type = tasks[index * 4 + 0];
  task.i = tasks[index * 4 + 1];
  task.j = tasks[index * 4 + 2];
  task.extra = tasks[index * 4 + 3];
  return task;
}

__device__ __forceinline__ void store_task(int32_t* tasks, int32_t index, TaskDesc task) {
  tasks[index * 4 + 0] = task.task_type;
  tasks[index * 4 + 1] = task.i;
  tasks[index * 4 + 2] = task.j;
  tasks[index * 4 + 3] = task.extra;
}

}  // namespace etc_mvp
