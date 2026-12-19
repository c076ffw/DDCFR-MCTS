"""Compare 100 matched-budget gamma candidate-generation configurations."""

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

from ddcfr.mcts.gamma_candidate_policies import create_gamma_candidate_policy
from ddcfr.mcts.gamma_schedule_mcts import GammaScheduleMCTS
from ddcfr.utils.logger import Logger
from scripts.play_ddcfr_vs_mcts import _solver_factory, train_ddcfr


ITERATIONS = 1000
TAU = 20
SIMULATIONS = 76
SIMULATION_BUDGET = 76000
SEED = 0
MCTS_SEED = 0
LOOP_COUNT = 100
SCREENING_RANGES = (
    (0.0, 5.0),
    (0.0, 10.0),
    (0.0, 20.0),
    (0.0, 30.0),
    (0.0, 50.0),
    (5.0, 15.0),
    (5.0, 25.0),
    (5.0, 30.0),
    (5.0, 50.0),
    (10.0, 30.0),
    (10.0, 50.0),
    (15.0, 30.0),
    (15.0, 50.0),
    (20.0, 30.0),
    (20.0, 50.0),
    (25.0, 30.0),
    (25.0, 40.0),
    (25.0, 50.0),
    (30.0, 50.0),
    (40.0, 50.0),
)
CANDIDATE_STYLES = (
    "uniform_random",
    "stratified_random",
    "lower_biased_random",
    "upper_biased_random",
)
SCREENING_POLICIES = (
    "all",
    "monotone_down_2",
    "monotone_down_3",
    "linear_2",
    "linear_3",
    "linear_4",
    "dynamic_2_4_2",
    "dynamic_4_2_2",
    "dynamic_2_6_2",
    "local_smooth_3",
    "local_smooth_5",
    "pair_high_mid_low",
)


def save_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def best_record(rows):
    return min(rows, key=lambda row: row["best_exploitability"])


def random_candidate_values(bounds, count, style, rng):
    low, high = bounds
    width = high - low
    if width == 0:
        return [float(low)]
    if style == "uniform_random":
        values = [rng.uniform(low, high) for _ in range(count)]
    elif style == "stratified_random":
        values = [
            low + (index + rng.random()) * width / count
            for index in range(count)
        ]
    elif style == "lower_biased_random":
        values = [rng.triangular(low, high, low) for _ in range(count)]
    elif style == "upper_biased_random":
        values = [rng.triangular(low, high, high) for _ in range(count)]
    else:
        raise ValueError(f"unknown random candidate style: {style}")
    if count >= 4 and rng.random() < 0.5:
        values[rng.randrange(count)] = low if rng.random() < 0.5 else high
    return sorted(set(round(float(value), 8) for value in values))


def make_loop_specs():
    specs = []
    for index in range(80):
        range_index, style_index = divmod(index, len(CANDIDATE_STYLES))
        bounds = SCREENING_RANGES[range_index]
        style = CANDIDATE_STYLES[style_index]
        rng = random.Random(41000 + index)
        count = rng.choice((3, 4, 5, 6, 8))
        values = random_candidate_values(bounds, count, style, rng)
        policy = SCREENING_POLICIES[index % len(SCREENING_POLICIES)]
        specs.append({
            "loop": index + 1,
            "phase": "random_range_screening",
            "gamma_range": list(bounds),
            "gamma_candidates": values,
            "candidate_style": style,
            "candidate_policy": policy,
            "center_schedule": None,
        })

    radii = (0.25, 0.5, 1.0, 2.0, 4.0)
    for index in range(20):
        loop = 81 + index
        rng = random.Random(52000 + index)
        radius = radii[index % len(radii)]
        count = (2, 3, 4, 3, 2)[index % 5]
        policy = f"schedule_band_{count}"
        # Refinement centers are selected from the best results found so far.
        # The center and jittered values around each depth form an irregular,
        # depth-specific candidate cloud while remaining within [0, 50].
        specs.append({
            "loop": loop,
            "phase": "schedule_refinement",
            "radius": radius,
            "candidate_count_per_depth": count,
            "candidate_style": "centered_random",
            "candidate_policy": policy,
            "rng_seed": 52000 + index,
        })
    return specs


def materialize_refinement_spec(spec, center_schedule):
    rng = random.Random(spec["rng_seed"])
    radius = spec["radius"]
    per_depth = []
    for center in center_schedule:
        center = min(50.0, max(0.0, float(center)))
        local_low = max(0.0, center - radius)
        local_high = min(50.0, center + radius)
        count = spec["candidate_count_per_depth"]
        local = [center]
        if local_high > local_low:
            local.extend(rng.uniform(local_low, local_high) for _ in range(count - 1))
        per_depth.append(sorted(set(round(value, 8) for value in local)))

    values = sorted({value for candidates in per_depth for value in candidates})
    if len(values) == 1:
        # A constant center schedule still needs a second valid search choice.
        value = values[0]
        neighbor = min(50.0, value + max(radius / 2, 0.01))
        if neighbor == value:
            neighbor = max(0.0, value - max(radius / 2, 0.01))
        values.append(neighbor)
        values.sort()
    spec = dict(spec)
    spec["gamma_range"] = [values[0], values[-1]]
    spec["gamma_candidates"] = values
    spec["center_schedule"] = list(center_schedule)
    return spec


def recommended_command(best, output_root):
    command = [
        "python scripts/play_ddcfr_vs_mcts.py",
        "  --baseline learned",
        f"  --iterations {ITERATIONS} --tau {TAU}",
        f"  --simulations {SIMULATIONS} --simulation-budget {SIMULATION_BUDGET}",
        f"  --gamma-range {best['gamma_range'][0]:g} {best['gamma_range'][1]:g}",
        f"  --gamma-candidate-values-file {output_root / 'best_gamma_candidates.json'}",
        f"  --seed {SEED} --mcts-seed {MCTS_SEED} --eval-interval 5",
        f"  --gamma-candidate-policy {best['policy']}",
    ]
    if best["center_schedule"] is not None:
        command.append(
            f"  --candidate-policy-schedule {output_root / 'best_candidate_policy_center_schedule.json'}"
        )
    return " \\\n".join(command)


def run(output_root, resume):
    output_root.mkdir(parents=True, exist_ok=resume)
    if not output_root.is_dir():
        raise ValueError(f"output path is not a directory: {output_root}")
    result_path = output_root / "loop_results.json"
    if result_path.exists() and not resume:
        raise ValueError(f"output already exists: {result_path}")
    if resume and result_path.exists():
        results = json.loads(result_path.read_text(encoding="utf-8"))
        completed = {row["loop"] for row in results["runs"]}
    else:
        results = {
            "config": {
                "iterations": ITERATIONS,
                "tau": TAU,
                "simulations_per_loop": SIMULATIONS,
                "simulation_budget_per_loop": SIMULATION_BUDGET,
                "simulated_iterations_per_loop": SIMULATIONS * ITERATIONS,
                "total_rollout_budget": LOOP_COUNT * SIMULATIONS,
                "total_simulated_iterations": LOOP_COUNT * SIMULATIONS * ITERATIONS,
                "seed": SEED,
                "mcts_seed": MCTS_SEED,
                "candidate_loop_count": LOOP_COUNT,
                "screening_gamma_ranges": [list(bounds) for bounds in SCREENING_RANGES],
                "gamma_ceiling": 50.0,
                "comparison_metric": "minimum terminal exploitability found in each fixed-budget MCTS search",
                "baseline_schedule_shared_across_loops": True,
            },
            "baseline": None,
            "runs": [],
            "recommended_policy": None,
        }
        completed = set()

    logger = Logger(writer_strings=[])
    try:
        if results["baseline"] is None:
            baseline_args = SimpleNamespace(
                iterations=ITERATIONS,
                tau=TAU,
                eval_interval=5,
                seed=SEED,
                baseline="learned",
                model=ROOT / "models" / "model.pkl",
            )
            _, baseline_training = train_ddcfr(baseline_args, logger)
            results["baseline"] = {
                "exploitability": baseline_training["exploitability"],
                "seconds": baseline_training["seconds"],
                "alpha_schedule": baseline_training["baseline_alpha_schedule"],
                "beta_schedule": baseline_training["baseline_beta_schedule"],
            }
            save_json(result_path, results)

        alpha_schedule = results["baseline"]["alpha_schedule"]
        beta_schedule = results["baseline"]["beta_schedule"]
        specs = make_loop_specs()

        for loop in range(1, LOOP_COUNT + 1):
            if loop in completed:
                continue
            spec = specs[loop - 1]
            center_schedule = spec.get("center_schedule")
            if spec["phase"] == "schedule_refinement":
                if not results["runs"]:
                    raise RuntimeError("schedule refinement requires completed screening loops")
                finalists = sorted(
                    results["runs"], key=lambda row: row["best_exploitability"],
                )[:10]
                center_row = finalists[(loop - 81) % len(finalists)]
                center_schedule = center_row["best_gamma_schedule"]
                spec = materialize_refinement_spec(spec, center_schedule)

            policy_name = spec["candidate_policy"]
            candidates = spec["gamma_candidates"]
            print(
                f"[loop {loop:03d}/{LOOP_COUNT}] start phase={spec['phase']} "
                f"policy={policy_name} range={spec['gamma_range']} "
                f"candidate_count={len(candidates)} budget={SIMULATIONS} rollouts",
                flush=True,
            )
            mcts = GammaScheduleMCTS(
                iterations=ITERATIONS,
                tau=TAU,
                gamma_candidates=candidates,
                alpha_schedule=alpha_schedule,
                beta_schedule=beta_schedule,
                solver_factory=lambda: _solver_factory(ITERATIONS, logger),
                reference_exploitability=results["baseline"]["exploitability"],
                simulations=SIMULATIONS,
                seed=MCTS_SEED,
                simulation_budget=SIMULATION_BUDGET,
                candidate_policy=create_gamma_candidate_policy(
                    policy_name,
                    center_schedule=center_schedule,
                ),
                candidate_policy_name=policy_name,
            )
            start = time.perf_counter()
            search = mcts.search()
            elapsed = time.perf_counter() - start
            if search["simulations_completed"] != SIMULATIONS:
                raise RuntimeError(f"loop {loop} did not complete its fixed rollout budget")
            row = {
                "loop": loop,
                "phase": spec["phase"],
                "policy": policy_name,
                "candidate_style": spec["candidate_style"],
                "gamma_range": spec["gamma_range"],
                "gamma_candidates": candidates,
                "center_schedule": center_schedule,
                "best_exploitability": search["best_exploitability"],
                "best_gamma_schedule": search["best_gamma_schedule"],
                "simulations_completed": search["simulations_completed"],
                "simulated_iterations": search["simulated_iterations"],
                "elapsed_seconds": elapsed,
                "mean_reward": math.fsum(
                    trace_row["reward"] for trace_row in search["trace"]
                ) / len(search["trace"]),
                "trace": search["trace"],
            }
            results["runs"].append(row)
            champion = best_record(results["runs"])
            results["recommended_policy"] = {
                "loop": champion["loop"],
                "policy": champion["policy"],
                "phase": champion["phase"],
                "gamma_range": champion["gamma_range"],
                "gamma_candidates": champion["gamma_candidates"],
                "center_schedule": champion["center_schedule"],
                "best_exploitability": champion["best_exploitability"],
                "best_gamma_schedule": champion["best_gamma_schedule"],
            }
            results["total_search_seconds"] = sum(
                item["elapsed_seconds"] for item in results["runs"]
            )
            save_json(result_path, results)
            print(
                f"[loop {loop:03d}/{LOOP_COUNT}] done best={row['best_exploitability']:.12g}; "
                f"champion loop={champion['loop']} {champion['policy']} "
                f"({champion['best_exploitability']:.12g}); elapsed={elapsed:.1f}s",
                flush=True,
            )

        champion = best_record(results["runs"])
        save_json(output_root / "best_gamma_candidates.json", {
            "gamma_candidates": champion["gamma_candidates"],
        })
        save_json(output_root / "best_candidate_schedule.json", champion["best_gamma_schedule"])
        center_path = None
        if champion["center_schedule"] is not None:
            center_path = output_root / "best_candidate_policy_center_schedule.json"
            save_json(center_path, {"gamma_schedule": champion["center_schedule"]})
        command = recommended_command(champion, output_root)
        results["recommended_command"] = command
        results["recommended_policy"]["center_schedule_path"] = (
            str(center_path) if center_path is not None else None
        )
        results["total_search_seconds"] = sum(
            item["elapsed_seconds"] for item in results["runs"]
        )
        save_json(result_path, results)
        (output_root / "recommended_command.txt").write_text(
            command + "\n", encoding="utf-8",
        )
        print("\n100 loops complete.", flush=True)
        print(f"Best loop: {champion['loop']}", flush=True)
        print(f"Best policy: {champion['policy']}", flush=True)
        print(f"Best gamma range: {champion['gamma_range']}", flush=True)
        print(f"Best gamma candidates: {champion['gamma_candidates']}", flush=True)
        print(f"Best exploitability: {champion['best_exploitability']:.12g}", flush=True)
        print(f"Best schedule: {champion['best_gamma_schedule']}", flush=True)
        print(f"Search seconds: {results['total_search_seconds']:.1f}", flush=True)
        print(f"Command:\n{command}", flush=True)
        print(f"Results: {result_path}", flush=True)
    finally:
        logger.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    output_root = args.output
    if output_root is None:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        output_root = ROOT / "results" / "gamma_candidate_loop_engineering" / run_id
    run(output_root, args.resume)


if __name__ == "__main__":
    main()
