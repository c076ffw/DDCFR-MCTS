"""Train DDCFR and DDCFR+MCTS independently, then compare exploitability.

Run from the repository root with the existing DDCFR conda environment:
    python scripts/play_ddcfr_vs_mcts.py --iterations 20
See scripts/README_ddcfr_vs_mcts.md for options and result interpretation.
"""

import argparse
import csv
import json
import math
import secrets
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = ROOT / "results" / "DDCFR_MCTS_Exploitability"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ddcfr.cfr import DDCFRSolver
from ddcfr.game.game_config import KuhnPoker
from ddcfr.mcts.full_horizon_mcts import FullHorizonParameterMCTS
from ddcfr.mcts.simulator import apply_action
from ddcfr.utils.convergence import save_convergence_plot, save_gamma_plot
from ddcfr.utils.logger import Logger


def positive_int(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def nonnegative_int(value):
    value = int(value)
    if value < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return value


def compare_exploitability(training):
    """Summarize the final exploitability values for both trained solvers."""
    ddcfr_value = training["ddcfr"]["exploitability"]
    mcts_value = training["mcts"]["exploitability"]
    if ddcfr_value < mcts_value:
        lower_value = "DDCFR"
    elif mcts_value < ddcfr_value:
        lower_value = "DDCFR+MCTS"
    else:
        lower_value = "equal"
    return {
        "ddcfr_exploitability": ddcfr_value,
        "mcts_exploitability": mcts_value,
        "mcts_minus_ddcfr": mcts_value - ddcfr_value,
        "lower_exploitability": lower_value,
    }


def print_metrics(comparison):
    print("\n最終Exploitability（小さいほど戦略の隙が小さい）")
    print(f"DDCFR      : {comparison['ddcfr_exploitability']:.10g}")
    print(f"DDCFR+MCTS : {comparison['mcts_exploitability']:.10g}")
    print(f"差（DDCFR+MCTS - DDCFR）: {comparison['mcts_minus_ddcfr']:+.10g}")
    print(f"Exploitabilityが小さい方: {comparison['lower_exploitability']}")


def training_row(solver, start_iteration, action, before, after, stats=None):
    alpha, beta, gamma, tau = action
    stats = stats or {}
    return {
        "start_iteration": start_iteration,
        "end_iteration": solver.num_iterations,
        "alpha": float(alpha),
        "beta": float(beta),
        "gamma": float(gamma),
        "tau": int(tau),
        "conv_before": float(before),
        "conv_after": float(after),
        "simulations": stats.get("simulations", 0),
        "simulated_iterations": stats.get("simulated_iterations", 0),
    }


def convergence_due(iteration, args):
    return iteration % args.eval_interval == 0 or iteration == args.iterations


def apply_training_action(solver, action, convergence_history, args):
    """Measure real training on the shared grid without changing block lengths."""
    alpha, beta, gamma, tau = action
    for _ in range(tau):
        apply_action(solver, (alpha, beta, gamma, 1))
        if convergence_due(solver.num_iterations, args):
            convergence_history.append({
                "iteration": solver.num_iterations,
                "exploitability": solver.calc_conv(),
            })
    if convergence_history[-1]["iteration"] == solver.num_iterations:
        return convergence_history[-1]["exploitability"]
    return solver.calc_conv()


def train_ddcfr(args, logger):
    start_time = time.perf_counter()
    game_config = KuhnPoker(iterations=args.iterations)
    history = []
    if args.baseline == "learned":
        import torch
        from ddcfr.cfr.cfr_env import CFREnv
        from ddcfr.es.cfr_model import CFRModel

        env = CFREnv(game_config, logger, args.iterations, seed=args.seed)
        model = CFRModel(env.observation_space, env.action_space, torch.device("cpu"))
        model.load_state_dict(torch.load(args.model, map_location="cpu"))
        model.eval()
        observation = env.reset()
        solver = env.solver
        done = False
        while not done:
            start_iteration = solver.num_iterations
            before = solver.conv_history[-1]
            action = model(observation)
            alpha, beta, gamma, tau = env._unscale_action(action)
            tau = min(tau, args.iterations - start_iteration)
            observation, _, done, _ = env.step(action)
            history.append(training_row(
                solver, start_iteration, (alpha, beta, gamma, tau),
                before, solver.conv_history[-1],
            ))
        # CFREnv already evaluates every real iteration for model observations.
        convergence_history = [
            {"iteration": iteration, "exploitability": conv}
            for iteration, conv in enumerate(solver.conv_history)
            if convergence_due(iteration, args)
        ]
    else:
        solver = DDCFRSolver(game_config, logger)
        before = solver.calc_conv()
        convergence_history = [{"iteration": 0, "exploitability": before}]
        while solver.num_iterations < args.iterations:
            start_iteration = solver.num_iterations
            tau = min(args.tau, args.iterations - start_iteration)
            action = (1.5, 0.0, 2.0, tau)
            after = apply_training_action(solver, action, convergence_history, args)
            history.append(training_row(solver, start_iteration, action, before, after))
            before = after
    return solver, {
        "iterations": solver.num_iterations,
        "exploitability": history[-1]["conv_after"],
        "seconds": time.perf_counter() - start_time,
        "history": history,
        "convergence_history": convergence_history,
    }


def train_mcts(args, logger):
    start_time = time.perf_counter()
    solver = DDCFRSolver(KuhnPoker(iterations=args.iterations), logger)
    mcts = FullHorizonParameterMCTS(
        total_iterations=args.iterations,
        simulations=args.simulations,
        max_depth=args.max_depth,
        tau=args.tau,
        seed=args.mcts_seed,
        alpha_range=tuple(args.alpha_range),
        beta_range=tuple(args.beta_range),
        gamma_range=tuple(args.gamma_range),
        simulation_budget=args.simulation_budget,
    )
    history = []
    convergence_history = [{"iteration": 0, "exploitability": solver.calc_conv()}]
    while solver.num_iterations < args.iterations:
        start_iteration = solver.num_iterations
        action, stats = mcts.search(solver)
        after = apply_training_action(solver, action, convergence_history, args)
        history.append(training_row(
            solver, start_iteration, action, stats["initial_conv"], after, stats,
        ))
    return solver, {
        "iterations": solver.num_iterations,
        "exploitability": history[-1]["conv_after"],
        "seconds": time.perf_counter() - start_time,
        "simulated_iterations": sum(row["simulated_iterations"] for row in history),
        "history": history,
        "convergence_history": convergence_history,
    }


def save_results(folder, result):
    # A new directory prevents overwriting any existing experiment or source.
    folder.mkdir(parents=True, exist_ok=False)
    with (folder / "result.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    with (folder / "training.csv").open("x", encoding="utf-8", newline="") as stream:
        fields = ["agent"] + list(result["training"]["ddcfr"]["history"][0])
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for agent, training in result["training"].items():
            for row in training["history"]:
                writer.writerow(dict(agent=agent, **row))
    convergence = {}
    with (folder / "convergence.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["agent", "iteration", "exploitability"])
        writer.writeheader()
        for agent, training in result["training"].items():
            curve = training["convergence_history"]
            for row in curve:
                writer.writerow(dict(agent=agent, **row))
            convergence["DDCFR" if agent == "ddcfr" else "DDCFR+MCTS"] = curve
    save_convergence_plot(convergence, folder / "convergence.png", "KuhnPoker convergence")
    gamma_series = {
        "DDCFR": result["training"]["ddcfr"]["history"],
        "DDCFR+MCTS": result["training"]["mcts"]["history"],
    }
    save_gamma_plot(gamma_series, folder / "gamma.png", "KuhnPoker gamma by iteration")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Compare DDCFR and DDCFR+MCTS by final exploitability in Kuhn Poker.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--iterations", type=positive_int, default=1000)
    parser.add_argument("--simulations", type=positive_int, default=12)
    parser.add_argument("--max-depth", type=positive_int, default=5)
    parser.add_argument("--tau", type=positive_int, default=20)
    parser.add_argument("--eval-interval", type=positive_int, default=1,
                        help="record convergence for both agents every N training "
                        "iterations, including iteration 0 and the final iteration")
    parser.add_argument("--seed", type=nonnegative_int, default=0,
                        help="training seed for the DDCFR baseline")
    parser.add_argument("--mcts-seed", type=nonnegative_int, default=None,
                        help="MCTS search seed; omit for fresh randomness on each run")
    parser.add_argument("--baseline", choices=["learned", "fixed"], default="learned",
                        help="learned DDCFR or fixed parameters (1.5, 0, 2)")
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "model.pkl",
                        help="ES checkpoint used by the learned DDCFR baseline")
    parser.add_argument("--alpha-range", type=float, nargs=2, default=(1.0, 2.0), metavar=("MIN", "MAX"))
    parser.add_argument("--beta-range", type=float, nargs=2, default=(-1.0, 0.0), metavar=("MIN", "MAX"))
    parser.add_argument("--gamma-range", type=float, nargs=2, default=(25.0, 30.0), metavar=("MIN", "MAX"))
    parser.add_argument("--simulation-budget", type=nonnegative_int, default=None,
                        help="simulated iterations per search; 0=unlimited; "
                        "default=max(iterations, simulations * max_depth * tau)")
    parser.add_argument("--output", type=Path,
                        help="save JSON/CSV and a convergence graph to a new directory; "
                        "default: results/DDCFR_MCTS_Exploitability/<UTC timestamp>")
    args = parser.parse_args(argv)
    if args.baseline == "learned" and not args.model.is_file():
        parser.error(f"model not found: {args.model}")
    if args.output is None:
        run_name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        args.output = DEFAULT_OUTPUT_ROOT / run_name
    if args.output.exists():
        parser.error(f"--output must be a new directory: {args.output}")
    for name in ("alpha_range", "beta_range", "gamma_range"):
        low, high = getattr(args, name)
        if not math.isfinite(low) or not math.isfinite(high) or low > high:
            parser.error(f"--{name.replace('_', '-')} must have finite MIN <= MAX")
    if args.simulation_budget is None:
        args.simulation_budget = max(
            args.iterations, args.simulations * args.max_depth * args.tau,
        )
    elif args.simulation_budget == 0:
        args.simulation_budget = None
    elif args.simulation_budget < args.iterations:
        parser.error("--simulation-budget must be >= --iterations, or 0 for unlimited")

    logger = Logger(writer_strings=[])
    try:
        _, ddcfr_training = train_ddcfr(args, logger)
        if args.mcts_seed is None:
            args.mcts_seed = secrets.randbits(128)
        _, mcts_training = train_mcts(args, logger)
        config = {key: str(value) if isinstance(value, Path) else value
                  for key, value in vars(args).items()}
        config["game"] = "KuhnPoker"
        training = {"ddcfr": ddcfr_training, "mcts": mcts_training}
        comparison = compare_exploitability(training)
        result = {
            "config": config,
            "training": training,
            "comparison": comparison,
        }
        print_metrics(comparison)
        save_results(args.output, result)
        return result
    finally:
        logger.close()


if __name__ == "__main__":
    main()
