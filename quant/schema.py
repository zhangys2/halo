"""Shared record, result and constant definitions for the ft-gemma quant pipeline.

Every module under quant/ imports its types from here; the specs in competition/specs/ own the semantics.
Module interfaces (each owned by one job, implemented against these types):
  gen.py           build_records(task, split, n, difficulty, first_seed) -> list[Record]   (params only, no reference)
  reference.py     solve_task_b(params) -> TaskBReference ; solve_task_a(params) -> TaskAReference   (numpy/scipy only)
  prompts.py       render_prompt(record) -> str   (Task B here; Task A added by the gen.py job)
  verify.py        verify(record, completion) -> VerifyResult ; verify_batch(pairs, workers) -> list[VerifyResult]
  eval.py          CLI: python quant/eval.py --model <id> --seed <n> [--backend hf|vllm]
  to_offline_grpo.py, sampling.py   data builders (later jobs)
reference.py and verify.py run inside the public Halo image: numpy, scipy and the standard library only.
"""

from typing import Literal, NotRequired, TypedDict

Task = Literal["task_a", "task_b"]
Split = Literal["draft", "heldout", "train"]
OptionType = Literal["call", "put"]

# Disjoint seed ranges (inclusive), from the Task A and Task B specs.
SEED_RANGES: dict[tuple[Task, Split], tuple[int, int]] = {
    ("task_b", "draft"): (1_000, 1_999),
    ("task_b", "heldout"): (10_000, 19_999),
    ("task_b", "train"): (100_000, 199_999),
    ("task_a", "heldout"): (20_000, 29_999),
    ("task_a", "train"): (200_000, 299_999),
}

FORMAT_CREDIT = 0.05
SANDBOX_TIMEOUT_SECONDS = 10.0
DAYS_PER_YEAR = 365.0


class Dividend(TypedDict):
    t: float
    amount: float


class TaskBParams(TypedDict):
    option_type: OptionType
    S0: float
    K: float
    T: float
    r: float
    sigma: float
    dividends: list[Dividend]


class TaskBReference(TypedDict):
    price: float
    delta: float
    price_err: float
    delta_err: float
    delta_bump: float
    obs_order: float
    richardson_applied: bool
    method: str


class TaskAParams(TypedDict):
    F: float
    T: float
    strikes: list[float]
    implied_vols: list[float]
    domain: list[float]


class TaskAReference(TypedDict):
    a: float
    b: float
    rho: float
    m: float
    sigma: float
    ref_rmse: float
    min_g: float
    min_w: float


class Record(TypedDict):
    id: str
    task: Task
    split: Split
    seed: int
    difficulty: str
    params: TaskBParams | TaskAParams
    reference: NotRequired[TaskBReference | TaskAReference]


VerifyStatus = Literal[
    "ok", "no_code", "timeout", "crash", "no_output", "bad_json", "non_finite", "missing_keys", "domain", "arbitrage"
]


class VerifyResult(TypedDict):
    reward: float
    passed: bool
    status: VerifyStatus
    detail: dict[str, float]
