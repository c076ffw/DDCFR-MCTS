"""Compare gamma candidate-generation settings without using prior schedules."""

import argparse
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ddcfr.mcts.gamma_candidates import (
    generate_gamma_candidate_config,
)
from ddcfr.mcts.gamma_schedule_mcts import GammaScheduleMCTS
from ddcfr.utils.logger import Logger
from scripts.play_ddcfr_vs_mcts import _solver_factory, train_ddcfr


SCREENING_DESIGN = (
    (0.0, 2.0, 11, "linear"),
    (0.0, 5.0, 21, "linear"),
    (0.0, 10.0, 41, "linear"),
    (0.0, 15.0, 31, "quadratic_low"),
    (0.0, 20.0, 41, "quadratic_high"),
    (0.0, 30.0, 61, "stratified_random"),
    (1.0, 5.0, 21, "logarithmic"),
    (2.0, 10.0, 31, "logarithmic"),
    (5.0, 15.0, 41, "uniform_random"),
    (10.0, 30.0, 41, "linear"),
    (0.0, 2.0, 3, "linear"),
    (0.0, 2.0, 5, "linear"),
    (0.0, 5.0, 3, "linear"),
    (0.0, 5.0, 5, "stratified_random"),
    (0.0, 10.0, 5, "linear"),
    (0.0, 10.0, 8, "quadratic_low"),
    (1.0, 5.0, 4, "logarithmic"),
    (2.0, 10.0, 8, "logarithmic"),
)


def save_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _spec_id(lower, upper, count, method, seed):
    return f"{lower:g}_{upper:g}_n{count}_{method}_g{seed}".replace(".", "p")


def make_screening_specs(generation_seed=0, limit=None):
    specs = []
    for index, (lower, upper, count, method) in enumerate(SCREENING_DESIGN):
        seed = generation_seed + index
        specs.append({
            "config_id": _spec_id(lower, upper, count, method, seed),
            "phase": "screening",
            "lower": lower,
            "upper": upper,
            "count": count,
            "method": method,
            "generation_seed": seed,
        })
    return specs[:limit] if limit is not None else specs


def make_refinement_specs(screening_rows, top_count=3):
    """Refine ranges, counts, and placement methods using settings only."""
    specs = []
    seen = set()
    finalists = sorted(
        screening_rows,
        key=lambda row: row["best_exploitability"],
    )[:top_count]
    for rank, row in enumerate(finalists):
        generation = row["generation"]
        lower = generation["lower"]
        upper = generation["upper"]
        count = generation["count_requested"]
        method = generation["method"]
        width = max(upper - lower, 1e-6)
        delta = width * 0.08
        alternatives = [
            (max(0.0, lower + delta), max(lower + delta, upper - delta), count, method),
            (max(0.0, lower - delta), upper + delta, count, method),
            (lower, upper, max(2, count - max(2, count // 5)), method),
            (lower, upper, count + max(2, count // 5), method),
            (
                lower,
                upper,
                count,
                "quadratic_low" if method != "quadratic_low" else "quadratic_high",
            ),
        ]
        for offset, (refined_low, refined_high, refined_count, refined_method) in enumerate(alternatives):
            seed = int(generation["seed"]) + 1000 + rank * 10 + offset
            key = (refined_low, refined_high, refined_count, refined_method, seed)
            if key in seen:
                continue
            seen.add(key)
            specs.append({
                "config_id": _spec_id(*key),
                "phase": "refinement",
                "parent_config_id": row["config_id"],
                "lower": refined_low,
                "upper": refined_high,
                "count": refined_count,
                "method": refined_method,
                "generation_seed": seed,
            })
    return specs


def _candidate_config(spec):
    return generate_gamma_candidate_config(
        spec["lower"], spec["upper"], spec["count"],
        spec["method"], spec["generation_seed"],
    )


def _evaluate_setting(
    spec,
    *,
    mcts_seed,
    iterations,
    tau,
    simulations,
    simulation_budget,
    alpha_schedule,
    beta_schedule,
    baseline_exploitability,
    logger,
):
    candidate_config = _candidate_config(spec)
    start = time.perf_counter()
    search = GammaScheduleMCTS(
        iterations=iterations,
        tau=tau,
        gamma_candidates=candidate_config["gamma_candidates"],
        alpha_schedule=alpha_schedule,
        beta_schedule=beta_schedule,
        solver_factory=lambda: _solver_factory(iterations, logger),
        reference_exploitability=baseline_exploitability,
        simulations=simulations,
        seed=mcts_seed,
        simulation_budget=simulation_budget,
    ).search()
    elapsed = time.perf_counter() - start
    if search["simulations_completed"] != min(simulations, simulation_budget // iterations):
        raise RuntimeError("MCTS did not complete the same-budget rollout count")
    return {
        "config_id": spec["config_id"],
        "phase": spec["phase"],
        "parent_config_id": spec.get("parent_config_id"),
        "mcts_seed": mcts_seed,
        "generation": candidate_config["generation"],
        "gamma_candidates": candidate_config["gamma_candidates"],
        "best_exploitability": search["best_exploitability"],
        "best_gamma_schedule": search["best_gamma_schedule"],
        "simulations_completed": search["simulations_completed"],
        "simulated_iterations": search["simulated_iterations"],
        "tree_depth": search["tree_depth"],
        "max_expanded_depth": search["max_expanded_depth"],
        "max_reached_depth": search["max_reached_depth"],
        "nodes_created": search["nodes_created"],
        "depth_stats": search["depth_stats"],
        "elapsed_seconds": elapsed,
        "trace": search["trace"],
    }


def _find_run(rows, config_id, mcts_seed):
    return next(
        (row for row in rows
         if row["config_id"] == config_id and row["mcts_seed"] == mcts_seed),
        None,
    )


def run(
    output_root,
    *,
    iterations=1000,
    tau=20,
    simulations=76,
    simulation_budget=76000,
    seed=0,
    screening_limit=None,
    skip_refinement=False,
    validation_top_k=3,
    validation_seeds=(0, 1, 2),
    resume=False,
):
    if simulation_budget < iterations:
        raise ValueError("simulation budget must fund at least one complete rollout")
    output_root.mkdir(parents=True, exist_ok=resume)
    if not output_root.is_dir():
        raise ValueError(f"output path is not a directory: {output_root}")
    result_path = output_root / "loop_results.json"
    if result_path.exists() and not resume:
        raise ValueError(f"output already exists: {result_path}")

    if resume and result_path.exists():
        results = json.loads(result_path.read_text(encoding="utf-8"))
        if results["config"]["iterations"] != iterations or results["config"]["tau"] != tau:
            raise ValueError("resume settings do not match the existing experiment")
        results["config"]["screening_design"] = [list(row) for row in SCREENING_DESIGN]
        results["config"]["validation_seeds"] = list(validation_seeds)
        results["config"]["skip_refinement"] = skip_refinement
    else:
        results = {
            "config": {
                "iterations": iterations,
                "tau": tau,
                "simulations_requested_per_search": simulations,
                "simulation_budget_per_search": simulation_budget,
                "ddcfr_seed": seed,
                "screening_design": [list(row) for row in SCREENING_DESIGN],
                "validation_seeds": list(validation_seeds),
                "skip_refinement": skip_refinement,
                "candidate_restriction": "none; same complete candidate set at every depth",
                "uses_previous_gamma_schedules_for_generation": False,
            },
            "baseline": None,
            "runs": [],
            "validation": [],
            "recommended_candidate_config": None,
        }

    result_path.parent.mkdir(parents=True, exist_ok=True)
    logger = Logger(writer_strings=[])
    try:
        if results["baseline"] is None:
            baseline_args = SimpleNamespace(
                iterations=iterations,
                tau=tau,
                eval_interval=5,
                seed=seed,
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
        baseline_exploitability = results["baseline"]["exploitability"]

        screening_specs = make_screening_specs(limit=screening_limit)
        for index, spec in enumerate(screening_specs, start=1):
            if _find_run(results["runs"], spec["config_id"], 0) is not None:
                continue
            print(
                f"[screen {index}/{len(screening_specs)}] {spec['config_id']} "
                f"range=[{spec['lower']:g},{spec['upper']:g}] n={spec['count']} "
                f"method={spec['method']}",
                flush=True,
            )
            row = _evaluate_setting(
                spec, mcts_seed=0, iterations=iterations, tau=tau,
                simulations=simulations, simulation_budget=simulation_budget,
                alpha_schedule=alpha_schedule, beta_schedule=beta_schedule,
                baseline_exploitability=baseline_exploitability, logger=logger,
            )
            results["runs"].append(row)
            save_json(result_path, results)
            print(
                f"  exploitability={row['best_exploitability']:.12g}; "
                f"nodes={row['nodes_created']}; time={row['elapsed_seconds']:.1f}s",
                flush=True,
            )

        screening_rows = [row for row in results["runs"] if row["phase"] == "screening"]
        refinement_specs = [] if skip_refinement else make_refinement_specs(screening_rows)
        for index, spec in enumerate(refinement_specs, start=1):
            if _find_run(results["runs"], spec["config_id"], 0) is not None:
                continue
            print(
                f"[refine {index}/{len(refinement_specs)}] {spec['config_id']} "
                f"parent={spec['parent_config_id']}",
                flush=True,
            )
            row = _evaluate_setting(
                spec, mcts_seed=0, iterations=iterations, tau=tau,
                simulations=simulations, simulation_budget=simulation_budget,
                alpha_schedule=alpha_schedule, beta_schedule=beta_schedule,
                baseline_exploitability=baseline_exploitability, logger=logger,
            )
            results["runs"].append(row)
            save_json(result_path, results)
            print(
                f"  exploitability={row['best_exploitability']:.12g}; "
                f"nodes={row['nodes_created']}; time={row['elapsed_seconds']:.1f}s",
                flush=True,
            )

        finalist_by_config = {}
        for row in sorted(
            results["runs"], key=lambda item: item["best_exploitability"],
        ):
            finalist_by_config.setdefault(row["config_id"], row)
        finalists = list(finalist_by_config.values())[:validation_top_k]
        validation_rows = results["validation"]
        for candidate_index, finalist in enumerate(finalists, start=1):
            config_id = finalist["config_id"]
            spec = {
                "config_id": config_id,
                "phase": "validation",
                "lower": finalist["generation"]["lower"],
                "upper": finalist["generation"]["upper"],
                "count": finalist["generation"]["count_requested"],
                "method": finalist["generation"]["method"],
                "generation_seed": finalist["generation"]["seed"],
            }
            for mcts_seed in validation_seeds:
                old = _find_run(results["runs"], config_id, mcts_seed)
                old_validation = _find_run(validation_rows, config_id, mcts_seed)
                if old is not None:
                    if old_validation is None:
                        validation_rows.append({
                            "config_id": config_id,
                            "mcts_seed": mcts_seed,
                            "best_exploitability": old["best_exploitability"],
                            "source": old["phase"],
                        })
                    continue
                if old_validation is not None:
                    continue
                print(
                    f"[seed check {candidate_index}/{len(finalists)}] "
                    f"{config_id} mcts_seed={mcts_seed}",
                    flush=True,
                )
                row = _evaluate_setting(
                    spec, mcts_seed=mcts_seed, iterations=iterations, tau=tau,
                    simulations=simulations, simulation_budget=simulation_budget,
                    alpha_schedule=alpha_schedule, beta_schedule=beta_schedule,
                    baseline_exploitability=baseline_exploitability, logger=logger,
                )
                results["runs"].append(row)
                validation_rows.append({
                    "config_id": config_id,
                    "mcts_seed": mcts_seed,
                    "best_exploitability": row["best_exploitability"],
                    "source": "validation",
                })
                save_json(result_path, results)

        validation_by_config = {}
        for row in validation_rows:
            validation_by_config.setdefault(row["config_id"], []).append(row)
        ranked = []
        for finalist in finalists:
            rows = validation_by_config.get(finalist["config_id"], [])
            if len(rows) < len(validation_seeds):
                continue
            ranked.append((
                math.fsum(row["best_exploitability"] for row in rows) / len(rows),
                finalist,
                rows,
            ))
        if not ranked:
            raise RuntimeError("no candidate setting completed multi-seed validation")
        mean_exploitability, winner, winner_validation = min(ranked, key=lambda item: item[0])
        selected_config = {
            "schema_version": 1,
            "generation": winner["generation"],
            "gamma_candidates": winner["gamma_candidates"],
            "selection": {
                "selected_by": "lowest mean best terminal exploitability across validation seeds",
                "validation_seeds": [row["mcts_seed"] for row in winner_validation],
                "mean_best_exploitability": mean_exploitability,
                "validation_results": winner_validation,
                "source_config_id": winner["config_id"],
            },
        }
        results["recommended_candidate_config"] = selected_config
        results["total_search_seconds"] = math.fsum(
            row["elapsed_seconds"] for row in results["runs"]
        )
        save_json(result_path, results)
        save_json(output_root / "best_gamma_candidate_config.json", selected_config)
        print("\nCandidate generation search complete.", flush=True)
        print(f"Selected config: {winner['config_id']}", flush=True)
        print(f"Generation: {winner['generation']}", flush=True)
        print(f"Gamma candidates: {winner['gamma_candidates']}", flush=True)
        print(f"Mean validation exploitability: {mean_exploitability:.12g}", flush=True)
        print(f"Results: {result_path}", flush=True)
        print(f"Load with: --gamma-candidate-config {output_root / 'best_gamma_candidate_config.json'}", flush=True)
        return results
    finally:
        logger.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--iterations", type=int, default=1000)
    parser.add_argument("--tau", type=int, default=20)
    parser.add_argument("--simulations", type=int, default=76)
    parser.add_argument("--simulation-budget", type=int, default=76000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--screening-limit", type=int, default=None,
                        help="run only the first N screening settings")
    parser.add_argument("--skip-refinement", action="store_true")
    parser.add_argument("--validation-top-k", type=int, default=3)
    parser.add_argument("--validation-seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args(argv)
    if min(args.iterations, args.tau, args.simulations, args.validation_top_k) <= 0:
        parser.error("iterations, tau, simulations, and validation-top-k must be positive")
    if args.simulation_budget < args.iterations:
        parser.error("simulation-budget must fund at least one full rollout")
    if args.screening_limit is not None and args.screening_limit <= 0:
        parser.error("screening-limit must be positive")
    if any(seed < 0 for seed in args.validation_seeds) or args.seed < 0:
        parser.error("seeds must be nonnegative")
    if len(set(args.validation_seeds)) != len(args.validation_seeds):
        parser.error("validation seeds must be unique")
    if args.output is None:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        args.output = ROOT / "results" / "gamma_candidate_loop_engineering" / run_id
    run(
        args.output,
        iterations=args.iterations,
        tau=args.tau,
        simulations=args.simulations,
        simulation_budget=args.simulation_budget,
        seed=args.seed,
        screening_limit=args.screening_limit,
        skip_refinement=args.skip_refinement,
        validation_top_k=args.validation_top_k,
        validation_seeds=tuple(args.validation_seeds),
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
