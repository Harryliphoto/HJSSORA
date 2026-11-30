"""Run PPOPolicy in a demo10-like loop (dataset-driven, time-slot grouping).

This rewrites the previous smoke test to mirror the structure of `examples/demo10.py`:
- read Pakistan benchmark CSV with GenerationTime
- for each time slot (same GenerationTime): decide for ALL tasks at once (batch)
- run simulation, collect per-task completion, compute ONE global reward for the group
- store transitions and periodically call `policy.update()`
"""

import csv
import os
import random
import sys
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    tqdm = None

current_file_path = os.path.abspath(__file__)
current_dir = os.path.dirname(current_file_path)
parent_dir = os.path.dirname(current_dir)
sys.path.insert(0, parent_dir)

PROJECT_ROOT = parent_dir

from core.env import Env  # noqa: E402
from core.task import Task  # noqa: E402
from examples.scenarios.scenario_5 import Scenario  # noqa: E402  # pylint: disable=wrong-import-position
from eval.metrics.metrics import AvgLatency, SuccessRate  # noqa: E402
from policies.ppo_policy import PPOPolicy  # noqa: E402


def create_log_dir(algo_name, **params):
    algo_dir = f"logs/{algo_name}"
    if not os.path.exists(algo_dir):
        os.makedirs(algo_dir)

    params_str = ""
    for key, value in params.items():
        params_str += f"{key}_{value}_"
    index = 0
    log_dir = f"{algo_dir}/{params_str}{index}"
    while os.path.exists(log_dir):
        index += 1
        log_dir = f"{algo_dir}/{params_str}{index}"
    os.makedirs(log_dir, exist_ok=True)
    return log_dir


# Global parameters (same naming as demo10)
num_epoch = 5
# More stable PPO updates: fewer, larger batches.
batch_size = 1024  # number of decisions (tasks) between updates

# Reproducibility. Note: GPU/cudnn nondeterminism may still exist.
SEED = 0


def _reward_from_task_info(task_info) -> float:
    status = task_info[0]
    if status == 0:
        task_trans_time, task_wait_time, task_exe_time = task_info[1]
        total_time = task_trans_time + task_wait_time + task_exe_time
        return -float(total_time)
    return -1e6


@dataclass
class PendingTaskRecord:
    state: List[float]
    action: int


def iter_groups_by_generation_time(csv_path: str) -> Iterable[Tuple[float, List[dict]]]:
    """Yield (generation_time, rows) grouped by GenerationTime.

    Uses the raw CSV string key to avoid float-equality grouping issues.
    Assumes the file is ordered by GenerationTime (as in typical datasets).
    """

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        current_key = None
        current_rows: List[dict] = []
        for row in reader:
            key = row.get("GenerationTime")
            if current_key is None:
                current_key = key
            if key != current_key:
                yield float(current_key), current_rows
                current_key = key
                current_rows = [row]
            else:
                current_rows.append(row)
        if current_key is not None and current_rows:
            yield float(current_key), current_rows


def count_groups_by_generation_time(csv_path: str) -> int:
    """Count number of GenerationTime groups for tqdm(total=...)."""
    total = 0
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        last_key = None
        for row in reader:
            key = row.get("GenerationTime")
            if last_key is None or key != last_key:
                total += 1
                last_key = key
    return total


def count_tasks(csv_path: str) -> int:
    """Count number of tasks (rows) in the CSV (excluding header)."""
    total = 0
    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for _ in reader:
            total += 1
    return total


def _process_completed_tasks(env: Env, policy: PPOPolicy, pending: Dict[int, PendingTaskRecord], train: bool) -> int:
    """Consume env.logger.task_info and finalize any completed tasks.

    Returns: number of decisions stored (tasks) for finalized tasks.
    """
    stored_decisions = 0
    for task_id in list(pending.keys()):
        if task_id not in env.logger.task_info:
            continue
        reward = _reward_from_task_info(env.logger.task_info[task_id])
        rec = pending.pop(task_id)
        if train:
            policy.store_transition(rec.state, rec.action, reward, next_state=None, done=True)
            stored_decisions += 1
    return stored_decisions


def run_epoch(env: Env, policy: PPOPolicy, csv_path: str, train=True, src_name: str = "e0"):
    """Demo10-like epoch.

    Differences vs demo10:
    - tasks with the same GenerationTime are treated as one slot/group
    - the policy makes a one-shot batch decision for the whole group
    - reward is computed once per group (sum of per-task rewards)
    """

    m1 = SuccessRate()
    m2 = AvgLatency()

    until = 0
    launched_task_cnt = 0
    completed_task_cnt = 0

    # task_id -> record
    pending_tasks: Dict[int, PendingTaskRecord] = {}
    stored_decisions = 0

    groups_iter = iter_groups_by_generation_time(csv_path)
    if tqdm is not None:
        total_tasks = None
        try:
            total_tasks = count_tasks(csv_path)
        except Exception:
            total_tasks = None
        pbar = tqdm(total=total_tasks)
    else:
        pbar = None

    for generated_time, rows in groups_iter:
        tasks: List[Task] = []
        for row in rows:
            tasks.append(
                Task(
                    id=int(row["TaskID"]),
                    task_size=float(row["TaskSize"]),
                    cycles_per_bit=float(row["CyclesPerBit"]),
                    trans_bit_rate=float(row["TransBitRate"]),
                    ddl=int(row["DDL"]),
                    src_name=src_name,
                    task_name=str(row.get("TaskName", "")),
                )
            )

        # Wait until the simulation reaches the slot's generation time.
        consecutive_run_errors = 0
        last_run_error = None
        while True:
            while env.done_task_info:
                env.done_task_info.pop(0)

            if env.now >= generated_time:
                # One decision per task (even if multiple tasks arrive at the same GenerationTime).
                for task in tasks:
                    action, state = policy.act(env, task)
                    dst_name = policy.action_to_node_name(action)
                    env.process(task=task, dst_name=dst_name)
                    launched_task_cnt += 1
                    pending_tasks[task.id] = PendingTaskRecord(state=state, action=action)
                break

            try:
                env.run(until=until)
            except Exception as e:
                # If a SimPy process raises, subsequent env.run() calls will keep
                # re-raising and time won't advance. Swallowing exceptions here can
                # make the loop appear "stuck".
                consecutive_run_errors += 1
                last_run_error = e
                if consecutive_run_errors >= 50:
                    raise RuntimeError(
                        f"env.run() failed repeatedly (now={env.now}, until={until}, generated_time={generated_time}). "
                        f"Last error: {type(e).__name__}: {e}. "
                        f"Common cause: src_name '{src_name}' not present in this scenario or a task process raised."
                    ) from e
            until += 1

        # Process any tasks that completed.
        newly_completed = _process_completed_tasks(env, policy, pending_tasks, train=train)
        stored_decisions += newly_completed
        completed_task_cnt += newly_completed

        if pbar is not None:
            pbar.update(len(tasks))

        if train and stored_decisions >= batch_size:
            r1 = m1.eval(env.logger.task_info)
            r2 = m2.eval(env.logger.task_info)
            if pbar is not None:
                pbar.set_postfix(
                    {
                        "Done": f"{completed_task_cnt}",
                        "Launched": f"{launched_task_cnt}",
                        "AvgLatency": f"{r2:.3f}",
                        "SuccessRate": f"{r1:.3f}",
                    }
                )
            else:
                print(
                    f"progress Done={completed_task_cnt} Launched={launched_task_cnt} "
                    f"AvgLatency={r2:.3f} SuccessRate={r1:.3f}"
                )
            policy.update()
            stored_decisions = 0

    # Drain the simulation until all launched tasks are processed.
    while env.task_count < launched_task_cnt or pending_tasks:
        until += 1
        try:
            env.run(until=until)
        except Exception as e:
            raise RuntimeError(
                f"env.run() failed during drain (now={env.now}, until={until}). "
                f"Error: {type(e).__name__}: {e}"
            ) from e
        newly_completed = _process_completed_tasks(env, policy, pending_tasks, train=train)
        stored_decisions += newly_completed
        completed_task_cnt += newly_completed
        if train and stored_decisions >= batch_size:
            policy.update()
            stored_decisions = 0

    if pbar is not None:
        pbar.close()

    return env


def create_env(scenario):
    env_cfg = os.path.join(PROJECT_ROOT, "core", "configs", "env_config_null.json")
    return Env(scenario, config_file=env_cfg, enable_logging=False)


def main():
    flag = "Tuple30K"

    # You can switch scenario config here. This demo assumes the scenario nodes are
    # compatible with the chosen source node name (src_name).
    scenario_config = os.path.join(
        PROJECT_ROOT,
        "examples",
        "scenarios",
        "configs",
        "config_Node8_WirelessNode15_overlap.json",
    )

    scenario = Scenario(config_file=str(scenario_config))
    env = create_env(scenario)

    train_csv = os.path.join(PROJECT_ROOT, "eval", "benchmarks", "Pakistan", "data", flag, "trainset.csv")
    test_csv = os.path.join(PROJECT_ROOT, "eval", "benchmarks", "Pakistan", "data", flag, "testset.csv")

    _ = create_log_dir("vis/PPO", flag=flag, num_epoch=num_epoch, batch_size=batch_size)

    # Conservative PPO hyperparams to reduce update variance / collapse.
    policy = PPOPolicy(
        env=env,
        lr=1e-4,
        clip_ratio=0.1,
        train_epochs=3,
        minibatch_size=256,
        target_kl=0.005,
        ent_coef=0.01,
        max_grad_norm=0.5,
    )

    # Make runs more reproducible.
    random.seed(SEED)
    try:
        import torch

        torch.manual_seed(SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(SEED)
    except Exception:
        pass

    # Pakistan demo10 uses src_name='e0'. If your scenario doesn't have 'e0',
    # pick an existing node to prevent SimPy exceptions and apparent "hangs".
    scenario_nodes = list(scenario.get_nodes().keys())
    default_src = "e0" if "e0" in scenario_nodes else ("n0" if "n0" in scenario_nodes else scenario_nodes[0])

    m1 = SuccessRate()
    m2 = AvgLatency()

    for epoch in range(num_epoch):
        print(f"Epoch {epoch+1}/{num_epoch}")

        env = create_env(scenario)
        env = run_epoch(env, policy, train_csv, train=True, src_name=default_src)
        print(f"Training - AvgLatency: {m2.eval(env.logger.task_info):.4f}, SuccessRate: {m1.eval(env.logger.task_info):.4f}")
        env.close()

        env = create_env(scenario)
        # Deterministic evaluation to avoid noisy/unstable metrics from sampling.
        prev_det = policy.deterministic
        policy.deterministic = True
        env = run_epoch(env, policy, test_csv, train=False, src_name=default_src)
        policy.deterministic = prev_det
        print(f"Testing  - AvgLatency: {m2.eval(env.logger.task_info):.4f}, SuccessRate: {m1.eval(env.logger.task_info):.4f}")
        print("==============================================")
        env.close()

    print("Final Testing Phase")
    env = create_env(scenario)
    prev_det = policy.deterministic
    policy.deterministic = True
    env = run_epoch(env, policy, test_csv, train=False, src_name=default_src)
    policy.deterministic = prev_det
    print(f"Testing  - AvgLatency: {m2.eval(env.logger.task_info):.4f}, SuccessRate: {m1.eval(env.logger.task_info):.4f}")
    env.close()


if __name__ == "__main__":
    main()
