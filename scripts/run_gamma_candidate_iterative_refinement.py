"""Iteratively refine MCTS gamma candidates until they beat learned DDCFR."""

import argparse
import json
import math
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ddcfr.mcts.gamma_schedule_mcts import GammaScheduleMCTS
from ddcfr.utils.logger import Logger
from scripts.play_ddcfr_vs_mcts import _solver_factory, train_ddcfr


ITERATIONS = 1000
TAU = 20
SIMULATIONS = 76
SIMULATION_BUDGET = 76000
SEED = 0
MCTS_SEED = 0
GAMMA_CEILING = 50.0
PRIOR_RESULTS = ROOT / "results/gamma_candidate_loop_engineering/20261218T220047_088841Z/loop_results.json"
PRIOR_PLAY_RESULT = ROOT / "results/DDCFR_MCTS_Exploitability/20261219T030638_249418Z/result.json"

STRATEGIES = (
    "baseline_local",
    "champion_local",
    "blend_25",
    "blend_50",
    "blend_75",
    "block_crossover",
    "fine_crossover",
    "smooth_champion",
    "smooth_blend",
    "segment_mutation",
    "top_schedule_mosaic",
    "baseline_extrapolation",
)
MUTATION_SCALES = (0.01, 0.03, 0.08, 0.2, 0.5, 1.0, 2.0)


def save_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def block_means(values, tau):
    return [
        clamp_gamma(math.fsum(values[start:start + tau]) / len(values[start:start + tau]))
        for start in range(0, len(values), tau)
    ]


def clamp_gamma(value):
    return round(min(GAMMA_CEILING, max(0.0, float(value))), 8)


def top_schedules(rows, count=10):
    unique = []
    seen = set()
    for row in sorted(rows, key=lambda item: item["best_exploitability"]):
        schedule = tuple(float(value) for value in row["best_gamma_schedule"])
        if schedule not in seen:
            seen.add(schedule)
            unique.append((row["best_exploitability"], list(schedule)))
        if len(unique) >= count:
            break
    return unique


def smooth_schedule(schedule, radius):
    result = []
    for index in range(len(schedule)):
        values = schedule[max(0, index - radius):min(len(schedule), index + radius + 1)]
        result.append(math.fsum(values) / len(values))
    return result


def make_target(strategy, baseline, champion, parents, rng):
    depth = len(baseline)
    if strategy == "baseline_local":
        return list(baseline)
    if strategy == "champion_local":
        return list(champion)
    if strategy.startswith("blend_"):
        fraction = int(strategy.split("_")[-1]) / 100.0
        other = rng.choice(parents) if parents else champion
        return [
            clamp_gamma((1 - fraction) * left + fraction * right)
            for left, right in zip(baseline, other)
        ]
    if strategy in ("block_crossover", "fine_crossover"):
        other = rng.choice(parents) if parents else champion
        target = []
        segment = rng.randint(2, 10) if strategy == "block_crossover" else rng.randint(1, 4)
        use_other = rng.random() < 0.5
        for index in range(depth):
            if index % segment == 0:
                use_other = not use_other
            target.append(other[index] if use_other else champion[index])
        return target
    if strategy == "smooth_champion":
        return smooth_schedule(champion, rng.choice((1, 2, 3, 5)))
    if strategy == "smooth_blend":
        other = rng.choice(parents) if parents else champion
        blended = [0.5 * left + 0.5 * right for left, right in zip(champion, other)]
        return smooth_schedule(blended, rng.choice((1, 2, 4)))
    if strategy == "segment_mutation":
        target = list(champion)
        start = rng.randrange(depth)
        end = min(depth, start + rng.randint(2, 12))
        shift = rng.choice((-1, -0.5, 0.5, 1, 2))
        for index in range(start, end):
            target[index] = clamp_gamma(target[index] + shift)
        return target
    if strategy == "top_schedule_mosaic":
        selected = rng.sample(parents, k=min(len(parents), rng.randint(2, 4))) if len(parents) >= 2 else [champion]
        target = []
        segment = rng.randint(2, 8)
        parent_index = rng.randrange(len(selected))
        for index in range(depth):
            if index % segment == 0:
                parent_index = rng.randrange(len(selected))
            target.append(selected[parent_index][index])
        return target
    if strategy == "baseline_extrapolation":
        factor = rng.choice((-0.5, 0.5, 1.25, 1.5, 2.0))
        return [
            clamp_gamma(base + factor * (best - base))
            for base, best in zip(baseline, champion)
        ]
    raise ValueError(f"unknown strategy: {strategy}")


def make_depth_pools(strategy, target, incumbent, baseline, loop, rng, seed_baseline):
    pools = []
    scale = MUTATION_SCALES[(loop - 1) % len(MUTATION_SCALES)]
    direction = -1.0 if ((loop // len(MUTATION_SCALES)) % 2) else 1.0
    for depth, target_value in enumerate(target):
        incumbent_value = incumbent[depth]
        values = [clamp_gamma(target_value), clamp_gamma(incumbent_value)]
        if seed_baseline:
            values.append(clamp_gamma(baseline[depth]))

        # Candidate counts vary by depth and cycle through narrow, balanced,
        # and wider local neighborhoods.
        count_mode = (depth + loop - 1) % 3
        requested = (2, 3, 4)[count_mode]
        relative_scale = scale * (0.5 + 1.5 * rng.random())
        delta = max(0.005, relative_scale * (1.0 + 0.1 * target_value))
        if strategy in ("baseline_local", "champion_local"):
            values.append(clamp_gamma(target_value + direction * delta))
        elif strategy in ("blend_25", "blend_50", "blend_75"):
            values.append(clamp_gamma(target_value - direction * delta))
        elif strategy in ("block_crossover", "fine_crossover", "top_schedule_mosaic"):
            values.append(clamp_gamma(target_value + rng.choice((-1.0, 1.0)) * delta))
        elif strategy in ("smooth_champion", "smooth_blend"):
            values.append(clamp_gamma(target_value + rng.gauss(0.0, delta)))
        elif strategy == "segment_mutation":
            values.append(clamp_gamma(target_value + rng.choice((-2.0, -1.0, 1.0, 2.0)) * delta))
        elif strategy == "baseline_extrapolation":
            residual = target_value - baseline[depth]
            values.append(clamp_gamma(target_value + direction * (abs(residual) * 0.25 + delta)))

        if requested >= 4:
            values.append(clamp_gamma(target_value - direction * delta * rng.uniform(1.25, 2.5)))
        if requested >= 3 and len(set(values)) < 3:
            values.append(clamp_gamma(target_value + rng.choice((-1.0, 1.0)) * delta * 2.0))

        unique = sorted(set(values))
        # Preserve the useful seed values, while keeping per-depth branching
        # bounded so the fixed MCTS budget can explore the tree.
        if len(unique) > requested and not seed_baseline:
            required = {clamp_gamma(target_value), clamp_gamma(incumbent_value)}
            extras = [value for value in unique if value not in required]
            unique = sorted(required | set(extras[:max(0, requested - len(required))]))
        pools.append(unique)
    return pools


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.output is None:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        args.output = ROOT / "results/gamma_candidate_iterative_refinement" / run_id
    output_root = args.output
    output_root.mkdir(parents=True, exist_ok=args.resume)
    result_path = output_root / "loop_results.json"
    if result_path.exists() and not args.resume:
        raise ValueError(f"output already exists: {result_path}")

    logger = Logger(writer_strings=[])
    try:
        if args.resume and result_path.exists():
            results = json.loads(result_path.read_text(encoding="utf-8"))
            baseline_result = results["baseline"]
            baseline = [
                clamp_gamma(value)
                for value in baseline_result["block_gamma_schedule"]
            ]
            rows = results["runs"]
            next_loop = len(rows) + 1
        else:
            baseline_args = SimpleNamespace(
                iterations=ITERATIONS,
                tau=TAU,
                eval_interval=5,
                seed=SEED,
                baseline="learned",
                model=ROOT / "models/model.pkl",
            )
            _, baseline_training = train_ddcfr(baseline_args, logger)
            baseline = block_means(baseline_training["baseline_gamma_schedule"], TAU)
            rows = []
            prior_rows = []
            if PRIOR_RESULTS.is_file():
                prior_rows = json.loads(PRIOR_RESULTS.read_text(encoding="utf-8"))["runs"]
            prior_champions = top_schedules(prior_rows, count=10)
            if not prior_champions:
                raise RuntimeError("no previous MCTS schedules were found to seed refinement")
            baseline_result = {
                "exploitability": baseline_training["exploitability"],
                "seconds": baseline_training["seconds"],
                "alpha_schedule": baseline_training["baseline_alpha_schedule"],
                "beta_schedule": baseline_training["baseline_beta_schedule"],
                "gamma_schedule": baseline_training["baseline_gamma_schedule"],
                "block_gamma_schedule": baseline,
            }
            results = {
                "config": {
                    "iterations": ITERATIONS,
                    "tau": TAU,
                    "simulations_per_loop": SIMULATIONS,
                    "simulation_budget_per_loop": SIMULATION_BUDGET,
                    "fixed_mcts_seed": MCTS_SEED,
                    "candidate_strategies": list(STRATEGIES),
                    "candidate_pool_sizes": "2 to 4 per depth, varied by depth",
                    "gamma_value_ceiling": GAMMA_CEILING,
                    "stop_condition": "strictly lower MCTS exploitability than learned DDCFR",
                    "previous_best_exploitability": prior_champions[0][0],
                },
                "baseline": baseline_result,
                "prior_best": {
                    "exploitability": prior_champions[0][0],
                    "gamma_schedule": prior_champions[0][1],
                },
                "runs": rows,
                "champion": {
                    "loop": 0,
                    "policy": "previous_best",
                    "best_exploitability": prior_champions[0][0],
                    "best_gamma_schedule": prior_champions[0][1],
                },
                "target_reached": False,
            }
            save_json(result_path, results)
            next_loop = 1

        alpha_schedule = baseline_result["alpha_schedule"]
        beta_schedule = baseline_result["beta_schedule"]
        baseline_exploitability = baseline_result["exploitability"]
        prior_schedule = results["prior_best"]["gamma_schedule"]

        while not results["target_reached"]:
            loop = next_loop
            rng = random.Random(99000 + loop)
            strategy = STRATEGIES[(loop - 1) % len(STRATEGIES)]
            champion = results["champion"]
            incumbent = champion["best_gamma_schedule"]
            candidates_from_runs = top_schedules(rows, count=10)
            parent_schedules = [schedule for _, schedule in candidates_from_runs]
            if not parent_schedules:
                parent_schedules = [prior_schedule]
            target = make_target(strategy, baseline, incumbent, parent_schedules, rng)
            target = [clamp_gamma(value) for value in target]
            seed_baseline = loop == 1
            depth_pools = make_depth_pools(
                strategy, target, incumbent, baseline, loop, rng, seed_baseline,
            )
            all_candidates = sorted({value for pool in depth_pools for value in pool})

            def per_depth_policy(depth, previous_gamma, gamma_candidates, tree_depth):
                del previous_gamma, gamma_candidates, tree_depth
                return depth_pools[depth]

            per_depth_policy.policy_name = f"depth_pool_{strategy}"
            seed_schedules = [incumbent]
            if tuple(target) != tuple(incumbent):
                seed_schedules.append(target)
            if seed_baseline and tuple(baseline) not in {
                tuple(schedule) for schedule in seed_schedules
            }:
                seed_schedules.append(list(baseline))

            print(
                f"[loop {loop:04d}] strategy={strategy} "
                f"candidate_values={len(all_candidates)} "
                f"depth_choices={min(map(len, depth_pools))}-{max(map(len, depth_pools))} "
                f"seeds={len(seed_schedules)} budget={SIMULATIONS}",
                flush=True,
            )
            mcts = GammaScheduleMCTS(
                iterations=ITERATIONS,
                tau=TAU,
                gamma_candidates=all_candidates,
                alpha_schedule=alpha_schedule,
                beta_schedule=beta_schedule,
                solver_factory=lambda: _solver_factory(ITERATIONS, logger),
                reference_exploitability=baseline_exploitability,
                simulations=SIMULATIONS,
                seed=MCTS_SEED,
                simulation_budget=SIMULATION_BUDGET,
                candidate_policy=per_depth_policy,
                candidate_policy_name=per_depth_policy.policy_name,
                initial_schedules=seed_schedules,
            )
            start = time.perf_counter()
            search = mcts.search()
            elapsed = time.perf_counter() - start
            if search["simulations_completed"] != SIMULATIONS:
                raise RuntimeError(f"loop {loop} did not complete its fixed rollout budget")

            row = {
                "loop": loop,
                "strategy": strategy,
                "candidate_policy": per_depth_policy.policy_name,
                "gamma_candidates": all_candidates,
                "depth_candidate_pools": depth_pools,
                "target_schedule": target,
                "seed_schedules": seed_schedules,
                "best_exploitability": search["best_exploitability"],
                "best_gamma_schedule": search["best_gamma_schedule"],
                "simulations_completed": search["simulations_completed"],
                "initial_schedules_evaluated": search["initial_schedules_evaluated"],
                "elapsed_seconds": elapsed,
                "trace": search["trace"],
            }
            rows.append(row)
            if row["best_exploitability"] < champion["best_exploitability"]:
                champion = {
                    "loop": loop,
                    "strategy": strategy,
                    "policy": per_depth_policy.policy_name,
                    "best_exploitability": row["best_exploitability"],
                    "best_gamma_schedule": row["best_gamma_schedule"],
                    "candidate_values": all_candidates,
                    "depth_candidate_pools": depth_pools,
                }
                results["champion"] = champion
            results["target_reached"] = champion["best_exploitability"] < baseline_exploitability
            results["total_search_seconds"] = sum(item["elapsed_seconds"] for item in rows)
            results["loops_completed"] = loop
            save_json(result_path, results)

            print(
                f"[loop {loop:04d}] done best={row['best_exploitability']:.12g}; "
                f"champion={champion['best_exploitability']:.12g}; "
                f"DDCFR={baseline_exploitability:.12g}; elapsed={elapsed:.1f}s "
                f"target_reached={results['target_reached']}",
                flush=True,
            )
            if results["target_reached"]:
                schedule_data = {
                    "iterations": ITERATIONS,
                    "tau": TAU,
                    "baseline_alpha_schedule": alpha_schedule,
                    "baseline_beta_schedule": beta_schedule,
                    "best_gamma_schedule": champion["best_gamma_schedule"],
                    "best_exploitability": champion["best_exploitability"],
                }
                schedule_path = output_root / "winning_gamma_schedule.json"
                save_json(schedule_path, schedule_data)
                results["winning_schedule_path"] = str(schedule_path)
                results["recommended_command"] = (
                    "python scripts/play_ddcfr_vs_mcts.py \\\n"
                    "  --baseline learned --iterations 1000 --tau 20 \\\n"
                    f"  --gamma-schedule {schedule_path} \\\n"
                    "  --seed 0 --eval-interval 5"
                )
                save_json(result_path, results)
                (output_root / "recommended_command.txt").write_text(
                    results["recommended_command"] + "\n", encoding="utf-8",
                )
                break
            next_loop = loop + 1

        print(f"Results: {result_path}", flush=True)
        if results["target_reached"]:
            print(f"Winning schedule: {results['winning_schedule_path']}", flush=True)
            print(results["recommended_command"], flush=True)
    finally:
        logger.close()


if __name__ == "__main__":
    main()
