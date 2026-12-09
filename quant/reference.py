"""Reference solutions for both tasks, selected by the record's task. numpy and scipy only."""

from quant.reference_task_a import solve_task_a
from quant.reference_task_b import solve_task_b
from quant.schema import Record, TaskAParams, TaskAReference, TaskBParams, TaskBReference


def solve(record: Record) -> TaskAReference | TaskBReference:
    if record["task"] == "task_b":
        params_b: TaskBParams = record["params"]
        return solve_task_b(params_b)
    if record["task"] == "task_a":
        params_a: TaskAParams = record["params"]
        return solve_task_a(params_a)
    raise ValueError(f"Unknown task: {record['task']!r}")
