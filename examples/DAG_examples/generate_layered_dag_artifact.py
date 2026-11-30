from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from core.layered_dag_generator import LayeredDAGConfig, LayeredDAGGenerator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch generate layered DAG artifacts")
    parser.add_argument("--count", type=int, default=50, help="Number of DAGs to generate")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(PROJECT_ROOT / "examples" / "artifacts" / "layered_dag_demo" / "width_0.8"),
        help="Directory to store generated DAG JSON and visualization files",
    )
    parser.add_argument("--stem-prefix", type=str, default="layered_dag_15", help="File stem prefix")
    parser.add_argument("--seed", type=int, default=35, help="Base random seed")
    parser.add_argument("--n-tasks-min", type=int, default=7, help="Minimum number of tasks per DAG")
    parser.add_argument("--n-tasks-max", type=int, default=15, help="Maximum number of tasks per DAG")
    parser.add_argument("--fat-min", type=float, default=0.8, help="Minimum layer width control")
    parser.add_argument("--fat-max", type=float, default=0.8, help="Maximum layer width control")
    parser.add_argument("--regularity-min", type=float, default=0.5, help="Minimum layer regularity control")
    parser.add_argument("--regularity-max", type=float, default=0.5, help="Maximum layer regularity control")
    parser.add_argument("--density-min", type=float, default=0.5, help="Minimum edge density control")
    parser.add_argument("--density-max", type=float, default=0.5, help="Maximum edge density control")
    parser.add_argument("--jump-min", type=int, default=1, help="Minimum jump span between layers")
    parser.add_argument("--jump-max", type=int, default=1, help="Maximum jump span between layers")
    parser.add_argument("--src-name", type=str, default="wn1", help="Source node name in generated tasks")
    parser.add_argument(
        "--write-manifest",
        action="store_true",
        help="Write a manifest JSON describing all generated DAG artifacts",
    )
    return parser.parse_args()


def _validate_ranges(args: argparse.Namespace) -> None:
    if args.n_tasks_min <= 0 or args.n_tasks_max <= 0:
        raise ValueError("n-tasks range must be positive")
    if args.n_tasks_min > args.n_tasks_max:
        raise ValueError("n-tasks-min cannot be greater than n-tasks-max")
    if args.n_tasks_max > 15:
        raise ValueError("n-tasks-max cannot exceed 10 because one DAG requires unique service categories")

    for lower_name, upper_name in (
        ("fat_min", "fat_max"),
        ("regularity_min", "regularity_max"),
        ("density_min", "density_max"),
    ):
        lower = float(getattr(args, lower_name))
        upper = float(getattr(args, upper_name))
        if lower > upper:
            raise ValueError(f"{lower_name} cannot be greater than {upper_name}")
        if lower < 0.0 or upper > 1.0:
            raise ValueError(f"{lower_name} and {upper_name} must be within [0, 1]")

    if args.jump_min <= 0 or args.jump_max <= 0:
        raise ValueError("jump range must be positive")
    if args.jump_min > args.jump_max:
        raise ValueError("jump-min cannot be greater than jump-max")


def _sample_parameters(args: argparse.Namespace, rng: random.Random) -> dict:
    return {
        "n_tasks": rng.randint(int(args.n_tasks_min), int(args.n_tasks_max)),
        "fat": rng.uniform(float(args.fat_min), float(args.fat_max)),
        "regularity": rng.uniform(float(args.regularity_min), float(args.regularity_max)),
        "density": rng.uniform(float(args.density_min), float(args.density_max)),
        "jump": rng.randint(int(args.jump_min), int(args.jump_max)),
    }


def _build_config(args: argparse.Namespace, *, seed: int, sampled: dict) -> LayeredDAGConfig:
    return LayeredDAGConfig(
        n_tasks=int(sampled["n_tasks"]),
        fat=float(sampled["fat"]),
        regularity=float(sampled["regularity"]),
        density=float(sampled["density"]),
        jump=int(sampled["jump"]),
        seed=int(seed),
        src_name=str(args.src_name),
    )


def main() -> None:
    args = parse_args()
    if int(args.count) <= 0:
        raise ValueError("count must be positive")
    _validate_ranges(args)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    rng = random.Random(int(args.seed))
    for index in range(int(args.count)):
        dag_seed = int(args.seed) + index
        sampled = _sample_parameters(args, rng)
        config = _build_config(args, seed=dag_seed, sampled=sampled)
        generator = LayeredDAGGenerator(config)
        dag = generator.generate()

        if int(args.count) == 1:
            stem = str(args.stem_prefix)
        else:
            stem = f"{args.stem_prefix}_{index + 1:04d}"

        exported = generator.export_dag(
            dag=dag,
            output_dir=str(output_dir),
            stem=stem,
            show=False,
        )

        record = {
            "index": index + 1,
            "seed": dag_seed,
            "parameters": {
                "n_tasks": int(sampled["n_tasks"]),
                "fat": round(float(sampled["fat"]), 6),
                "regularity": round(float(sampled["regularity"]), 6),
                "density": round(float(sampled["density"]), 6),
                "jump": int(sampled["jump"]),
            },
            "application_id": dag.application_id,
            "json": exported["json"],
            "visualization": exported["visualization"],
        }
        manifest.append(record)

        print(f"[{index + 1}/{args.count}] application_id={dag.application_id}")
        print(
            "parameters="
            f"n_tasks={sampled['n_tasks']}, fat={sampled['fat']:.4f}, regularity={sampled['regularity']:.4f}, "
            f"density={sampled['density']:.4f}, jump={sampled['jump']}"
        )
        print(f"json={exported['json']}")
        print(f"visualization={exported['visualization']}")

    if args.write_manifest:
        manifest_path = output_dir / f"{args.stem_prefix}_manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as file:
            json.dump(manifest, file, indent=2, ensure_ascii=False)
        print(f"manifest={manifest_path}")


if __name__ == "__main__":
    main()