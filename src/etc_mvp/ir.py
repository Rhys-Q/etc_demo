from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal


ScheduleName = Literal["static", "dynamic", "baseline"]
WorkloadName = Literal["split_reduction", "moe"]


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[Any, ...]
    dtype: str = "float32"
    device: str = "cuda"


@dataclass(frozen=True)
class EventTensorSpec:
    name: str
    shape: tuple[Any, ...]
    wait_count: int | None = None
    dynamic_wait_count: bool = False


@dataclass(frozen=True)
class TaskGrid:
    name: str
    task_type: int
    tile_num: int | tuple[Any, ...]
    args: dict[str, Any] = field(default_factory=dict)
    in_edges: tuple[str, ...] = ()
    out_edges: tuple[str, ...] = ()


@dataclass(frozen=True)
class CompiledGraph:
    workload: WorkloadName
    schedule: ScheduleName
    task_grids: tuple[TaskGrid, ...]
    event_tensors: tuple[EventTensorSpec, ...]


@dataclass
class GraphModule:
    """Small structural IR used to select the fixed MVP CUDA templates."""

    task_grids: list[TaskGrid] = field(default_factory=list)
    event_tensors: list[EventTensorSpec] = field(default_factory=list)
    tensor_specs: list[TensorSpec] = field(default_factory=list)

    def add_tensor(self, spec: TensorSpec) -> TensorSpec:
        self.tensor_specs.append(spec)
        return spec

    def add_event_tensor(self, spec: EventTensorSpec) -> EventTensorSpec:
        self.event_tensors.append(spec)
        return spec

    def add_task_grid(self, grid: TaskGrid) -> TaskGrid:
        self.task_grids.append(grid)
        return grid

    def compile(
        self,
        *,
        schedule: ScheduleName = "static",
        workload: WorkloadName = "split_reduction",
    ) -> CompiledGraph:
        if schedule not in {"static", "dynamic", "baseline"}:
            raise ValueError(f"unsupported schedule: {schedule}")
        if workload not in {"split_reduction", "moe"}:
            raise ValueError(f"unsupported workload: {workload}")
        return CompiledGraph(
            workload=workload,
            schedule=schedule,
            task_grids=tuple(self.task_grids),
            event_tensors=tuple(self.event_tensors),
        )


def split_reduction_graph() -> GraphModule:
    graph = GraphModule()
    graph.add_tensor(TensorSpec("A", ("n*32", 128)))
    graph.add_tensor(TensorSpec("B", ("n*32", 4)))
    graph.add_tensor(TensorSpec("C", ("n*32",)))
    graph.add_event_tensor(EventTensorSpec("E", ("n",), wait_count=4))
    graph.add_task_grid(
        TaskGrid(
            name="partial_sum",
            task_type=0,
            tile_num=("n", 4),
            out_edges=("ij->i",),
        )
    )
    graph.add_task_grid(
        TaskGrid(
            name="final_sum",
            task_type=1,
            tile_num=("n",),
            in_edges=("i->i",),
        )
    )
    return graph


def moe_graph(block_t: int = 16) -> GraphModule:
    graph = GraphModule()
    graph.add_tensor(TensorSpec("X", ("T", 128)))
    graph.add_tensor(TensorSpec("Hidden", ("T*K", 256)))
    graph.add_tensor(TensorSpec("Y", ("T", 128)))
    graph.add_event_tensor(
        EventTensorSpec("E_moe", ("num_group_tiles",), dynamic_wait_count=True)
    )
    graph.add_task_grid(
        TaskGrid(
            name="group_gemm_1",
            task_type=2,
            tile_num="num_group_tiles",
            args={"block_t": block_t},
            out_edges=("i->topk[i, :]",),
        )
    )
    graph.add_task_grid(
        TaskGrid(
            name="group_gemm_2",
            task_type=3,
            tile_num="num_group_tiles",
            args={"block_t": block_t},
            in_edges=("e->range(exp_indptr[e], exp_indptr[e+1])",),
        )
    )
    return graph
