"""Run a single wireless task through the discrete-event simulator."""

from pathlib import Path

from core.env import Env
from core.task import Task
from examples.scenarios.scenario_5 import Scenario


def main():
    root = Path(__file__).resolve().parents[1]
    scenario = Scenario(config_file=str(root / "examples/scenarios/configs/config_5.json"))
    env = Env(scenario, config_file=str(root / "core/configs/env_config_null.json"))
    task = Task(
        id=0,
        task_size=1e8,
        cycles_per_bit=10,
        trans_bit_rate=1e9,
        src_name="wn0",
        service_category="A",
    )
    try:
        env.process(task=task, dst_name="n1")
        env.run(until=20)
        print(f"Average node energy: {env.avg_node_energy():.6f}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
