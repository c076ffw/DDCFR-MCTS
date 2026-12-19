"""Compare learned DDCFR with DDCFR using a precomputed MCTS gamma schedule."""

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
DEFAULT_BEST_GAMMA_RANGE = (0.0, 11.88251275)
DEFAULT_BEST_CANDIDATES_PATH = ROOT / "configs" / "mcts_gamma_candidates_best.json"
DEFAULT_BEST_CENTER_PATH = ROOT / "configs" / "mcts_gamma_candidate_center_best.json"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ddcfr.cfr import DDCFRSolver
from ddcfr.game.game_config import KuhnPoker
from ddcfr.mcts.gamma_candidate_policies import (
    POLICY_NAMES as GAMMA_CANDIDATE_POLICY_NAMES,
    create_gamma_candidate_policy,
)
from ddcfr.mcts.gamma_schedule_mcts import (
    GammaScheduleMCTS,
    run_random_schedule_search,
)
from ddcfr.utils.convergence import (
    save_convergence_plot,
    save_gamma_plot,
    save_parameter_plot,
    save_search_plot,
)
from ddcfr.utils.logger import Logger


def positive_int(value):
    try:
        value = int(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError("must be a positive integer")
    if value <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def nonnegative_int(value):
    try:
        value = int(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    if value < 0:
        raise argparse.ArgumentTypeError("must be a nonnegative integer")
    return value


def positive_float(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError("must be a positive number")
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be a finite positive number")
    return value


def generate_gamma_candidates(gamma_range, gamma_step):
    low, high = gamma_range
    if (
        not math.isfinite(low)
        or not math.isfinite(high)
        or low > high
        or not math.isfinite(gamma_step)
        or gamma_step <= 0
    ):
        raise ValueError("gamma range must be finite and ordered; step must be positive")
    count = int(math.floor((high - low) / gamma_step + 1e-12))
    values = [round(low + index * gamma_step, 12) for index in range(count + 1)]
    if not values:
        values = [float(low)]
    return [float(value) for value in values]


def convergence_due(iteration, iterations, eval_interval):
    return iteration % eval_interval == 0 or iteration == iterations


def compare_exploitability(ddcfr_value, mcts_value):
    if ddcfr_value < mcts_value:
        lower_value = "DDCFR"
    elif mcts_value < ddcfr_value:
        lower_value = "DDCFR+MCTS"
    else:
        lower_value = "equal"
    improvement_rate = None
    if ddcfr_value > 0:
        improvement_rate = (ddcfr_value - mcts_value) / ddcfr_value * 100
    return {
        "ddcfr_exploitability": ddcfr_value,
        "mcts_exploitability": mcts_value,
        "mcts_minus_ddcfr": mcts_value - ddcfr_value,
        "improvement_rate_percent": improvement_rate,
        "lower_exploitability": lower_value,
    }


def print_metrics(comparison):
    print("\n最終Exploitability（小さいほど戦略の隙が小さい）")
    print(f"DDCFR      : {comparison['ddcfr_exploitability']:.10g}")
    print(f"DDCFR+MCTS : {comparison['mcts_exploitability']:.10g}")
    print(f"差（DDCFR+MCTS - DDCFR）: {comparison['mcts_minus_ddcfr']:+.10g}")
    rate = comparison["improvement_rate_percent"]
    if rate is None:
        print("改善率 : N/A（DDCFRのExploitabilityが0）")
    else:
        print(f"改善率 : {rate:+.6g}%")
    print(f"Exploitabilityが小さい方: {comparison['lower_exploitability']}")


def _empty_schedules():
    return {
        "baseline_alpha_schedule": [],
        "baseline_beta_schedule": [],
        "baseline_gamma_schedule": [],
    }


def _append_parameter_rows(
    parameter_history,
    schedules,
    start_iteration,
    end_iteration,
    alpha,
    beta,
    gamma,
    tau,
    exploitability_values,
):
    for zero_based_iteration in range(start_iteration, end_iteration):
        schedules["baseline_alpha_schedule"].append(float(alpha))
        schedules["baseline_beta_schedule"].append(float(beta))
        schedules["baseline_gamma_schedule"].append(float(gamma))
        parameter_history.append({
            "iteration": zero_based_iteration + 1,
            "alpha": float(alpha),
            "beta": float(beta),
            "gamma": float(gamma),
            "tau": int(tau),
            "exploitability": exploitability_values[zero_based_iteration + 1],
        })


def train_ddcfr(args, logger):
    """Run the existing baseline unchanged while recording expanded schedules."""
    start_time = time.perf_counter()
    game_config = KuhnPoker(iterations=args.iterations)
    parameter_history = []
    block_history = []
    schedules = _empty_schedules()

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
            conv_before = float(solver.conv_history[-1])
            action = model(observation)
            alpha, beta, gamma, tau = env._unscale_action(action)
            tau = min(tau, args.iterations - start_iteration)
            observation, _, done, _ = env.step(action)
            end_iteration = solver.num_iterations
            conv_values = [float(value) for value in solver.conv_history]
            _append_parameter_rows(
                parameter_history,
                schedules,
                start_iteration,
                end_iteration,
                alpha,
                beta,
                gamma,
                min(tau, end_iteration - start_iteration),
                conv_values,
            )
            block_history.append({
                "start_iteration": start_iteration,
                "end_iteration": end_iteration,
                "alpha": float(alpha),
                "beta": float(beta),
                "gamma": float(gamma),
                "tau": end_iteration - start_iteration,
                "conv_before": conv_before,
                "conv_after": float(solver.conv_history[-1]),
            })
        all_convergence = [float(value) for value in solver.conv_history]
    else:
        solver = DDCFRSolver(game_config, logger)
        initial_conv = float(solver.calc_conv())
        all_convergence = [None] * (args.iterations + 1)
        all_convergence[0] = initial_conv
        last_eval_conv = initial_conv
        for start_iteration in range(0, args.iterations, args.tau):
            tau = min(args.tau, args.iterations - start_iteration)
            alpha, beta, gamma = 1.5, 0.0, 2.0
            conv_before = last_eval_conv
            for _ in range(tau):
                solver.num_iterations += 1
                solver.iteration(alpha=alpha, beta=beta, gamma=gamma)
                iteration = solver.num_iterations
                conv = None
                if convergence_due(iteration, args.iterations, args.eval_interval):
                    conv = float(solver.calc_conv())
                    all_convergence[iteration] = conv
                    last_eval_conv = conv
                parameter_history.append({
                    "iteration": iteration,
                    "alpha": alpha,
                    "beta": beta,
                    "gamma": gamma,
                    "tau": tau,
                    "exploitability": conv,
                })
                schedules["baseline_alpha_schedule"].append(alpha)
                schedules["baseline_beta_schedule"].append(beta)
                schedules["baseline_gamma_schedule"].append(gamma)
            conv_after = float(solver.calc_conv())
            block_history.append({
                "start_iteration": start_iteration,
                "end_iteration": solver.num_iterations,
                "alpha": alpha,
                "beta": beta,
                "gamma": gamma,
                "tau": tau,
                "conv_before": conv_before,
                "conv_after": conv_after,
            })

    convergence_history = [
        {"iteration": iteration, "exploitability": conv}
        for iteration, conv in enumerate(all_convergence)
        if conv is not None and convergence_due(iteration, args.iterations, args.eval_interval)
    ]
    # The fixed baseline records only requested evaluations; ensure the final
    # value exists even if its iteration was not already sampled.
    if not convergence_history or convergence_history[-1]["iteration"] != args.iterations:
        convergence_history.append({
            "iteration": args.iterations,
            "exploitability": float(solver.calc_conv()),
        })

    if len(parameter_history) != args.iterations:
        raise RuntimeError("baseline parameter schedule length does not match iterations")
    training = {
        "iterations": solver.num_iterations,
        "exploitability": float(solver.calc_conv()),
        "seconds": time.perf_counter() - start_time,
        "history": parameter_history,
        "blocks": block_history,
        "convergence_history": convergence_history,
        **schedules,
    }
    return solver, training


def _solver_factory(iterations, logger):
    return DDCFRSolver(KuhnPoker(iterations=iterations), logger)


def run_scheduled_cfr(
    *,
    iterations,
    tau,
    alpha_schedule,
    beta_schedule,
    gamma_schedule,
    solver_factory,
    eval_interval,
):
    """Run a fixed schedule from iteration zero and record requested evaluations."""
    expected_depth = math.ceil(iterations / tau)
    if len(alpha_schedule) != iterations or len(beta_schedule) != iterations:
        raise ValueError("alpha and beta schedules must match iterations")
    if len(gamma_schedule) != expected_depth:
        raise ValueError(f"gamma schedule must have {expected_depth} block values")
    start_time = time.perf_counter()
    solver = solver_factory()
    if solver.num_iterations != 0:
        raise ValueError("solver_factory must return a fresh solver at iteration 0")

    convergence_history = [{
        "iteration": 0,
        "exploitability": float(solver.calc_conv()),
    }]
    history = []
    for zero_based_iteration in range(iterations):
        alpha = float(alpha_schedule[zero_based_iteration])
        beta = float(beta_schedule[zero_based_iteration])
        gamma = float(gamma_schedule[zero_based_iteration // tau])
        solver.num_iterations += 1
        solver.iteration(alpha=alpha, beta=beta, gamma=gamma)

        iteration = zero_based_iteration + 1
        conv = None
        if convergence_due(iteration, iterations, eval_interval):
            conv = float(solver.calc_conv())
            convergence_history.append({
                "iteration": iteration,
                "exploitability": conv,
            })
        history.append({
            "iteration": iteration,
            "alpha": alpha,
            "beta": beta,
            "gamma": gamma,
            "tau": min(tau, iterations - (zero_based_iteration // tau) * tau),
            "exploitability": conv,
        })

    if solver.num_iterations != iterations:
        raise RuntimeError("production CFR did not complete the requested horizon")
    if convergence_history[-1]["iteration"] != iterations:
        convergence_history.append({
            "iteration": iterations,
            "exploitability": float(solver.calc_conv()),
        })
    final_exploitability = float(solver.calc_conv())
    return solver, {
        "iterations": solver.num_iterations,
        "exploitability": final_exploitability,
        "seconds": time.perf_counter() - start_time,
        "history": history,
        "convergence_history": convergence_history,
    }


def load_saved_schedule(path, iterations, tau, baseline_schedules):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("iterations") != iterations or data.get("tau") != tau:
        raise ValueError("saved schedule iterations/tau do not match this run")
    for name in ("baseline_alpha_schedule", "baseline_beta_schedule"):
        if data.get(name) != baseline_schedules[name]:
            raise ValueError(f"saved {name} does not match the current DDCFR baseline")
    schedule = data.get("best_gamma_schedule")
    if not isinstance(schedule, list) or len(schedule) != math.ceil(iterations / tau):
        raise ValueError("saved best_gamma_schedule has the wrong length")
    if not all(math.isfinite(float(value)) for value in schedule):
        raise ValueError("saved gamma schedule contains a non-finite value")
    return [float(value) for value in schedule], data.get("best_exploitability")


def load_candidate_policy_schedule(path, expected_depth):
    data = json.loads(path.read_text(encoding="utf-8"))
    schedule = data.get("gamma_schedule") if isinstance(data, dict) else data
    if not isinstance(schedule, list) or len(schedule) != expected_depth:
        raise ValueError(f"candidate policy schedule must contain {expected_depth} values")
    if not all(math.isfinite(float(value)) for value in schedule):
        raise ValueError("candidate policy schedule contains a non-finite value")
    return [float(value) for value in schedule]


def load_gamma_candidate_values(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    values = data.get("gamma_candidates") if isinstance(data, dict) else data
    if not isinstance(values, list) or not values:
        raise ValueError("candidate values file must contain a non-empty list")
    values = [float(value) for value in values]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("gamma candidate values must be finite")
    if len(set(values)) != len(values):
        raise ValueError("gamma candidate values must be unique")
    return sorted(values)


def print_search_summary(search, gamma_candidates, tau, iterations, random_search=None):
    print("\nMCTSγスケジュール探索")
    print(f"総反復回数            : {iterations}")
    print(f"tau                   : {tau}")
    print(f"探索木の深さ          : {search['tree_depth']}")
    print(f"γ候補                 : {gamma_candidates}")
    print(f"シミュレーション回数  : {search['simulations_requested']}")
    print(f"完了回数              : {search['simulations_completed']}")
    print(f"生成ノード数          : {search['nodes_created']}")
    print(f"UCB1探索係数          : {search['exploration_constant']}")
    print(f"候補生成方針          : {search.get('candidate_policy', 'all')}")
    print(f"報酬                  : {search['reward_definition']}")
    print(f"最大展開深さ          : {search['max_expanded_depth']}")
    print(f"探索CFR反復数         : {search['simulated_iterations']}")
    print(f"最良γスケジュール     : {search['best_gamma_schedule']}")
    print(f"最良Exploitability    : {search['best_exploitability']:.10g}")
    trace = search.get("trace", [])
    if trace:
        sample_indices = sorted(set([
            0,
            len(trace) // 4,
            len(trace) // 2,
            (3 * len(trace)) // 4,
            len(trace) - 1,
        ]))
        progress = ", ".join(
            f"{trace[index]['simulation']}回:"
            f"{trace[index]['best_exploitability']:.5g}"
            for index in sample_indices
        )
        print(f"最良値の推移          : {progress}")
    if random_search is not None:
        print(
            "ランダム探索最良値    : "
            f"{random_search['best_exploitability']:.10g}"
            f"（{random_search['simulations_completed']}回）"
        )


def print_timing(timing):
    print("\n実行時間")
    print(f"既存DDCFR             : {timing['baseline_seconds']:.3f} 秒")
    print(f"MCTS探索              : {timing['mcts_search_seconds']:.3f} 秒")
    if timing.get("random_search_seconds") is not None:
        print(f"ランダム探索比較      : {timing['random_search_seconds']:.3f} 秒")
    print(f"本番CFR               : {timing['production_cfr_seconds']:.3f} 秒")
    print(
        "DDCFR+MCTS合計（探索＋本番CFR）: "
        f"{timing['mcts_and_production_seconds']:.3f} 秒"
    )
    print(
        "DDCFR実行を含む比較合計        : "
        f"{timing['comparison_pipeline_seconds']:.3f} 秒"
    )
    print(f"実験全体                            : {timing['experiment_total_seconds']:.3f} 秒")


def _write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def save_results(folder, result, experiment_start=None):
    folder.mkdir(parents=True, exist_ok=False)

    with (folder / "training.csv").open("x", encoding="utf-8", newline="") as stream:
        fields = [
            "agent", "iteration", "alpha", "beta", "gamma", "tau",
            "exploitability",
        ]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for agent, training in result["training"].items():
            for row in training["history"]:
                writer.writerow({"agent": agent, **row})

    convergence = {}
    with (folder / "convergence.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["agent", "iteration", "exploitability"],
        )
        writer.writeheader()
        for agent, training in result["training"].items():
            curve = training["convergence_history"]
            for row in curve:
                writer.writerow({"agent": agent, **row})
            convergence["DDCFR" if agent == "ddcfr" else "DDCFR+MCTS"] = curve

    schedules = result["schedules"]
    _write_json(folder / "gamma_schedule.json", schedules)
    search_trace = result["mcts_search"].get("trace", [])
    if search_trace:
        with (folder / "mcts_search.csv").open(
            "x", encoding="utf-8", newline="",
        ) as stream:
            fields = [
                "simulation", "final_exploitability", "best_exploitability",
                "reward", "selected_tree_depth", "gamma_schedule",
            ]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in search_trace:
                saved_row = dict(row)
                saved_row["gamma_schedule"] = json.dumps(row["gamma_schedule"])
                writer.writerow(saved_row)
    random_search = result.get("random_search")
    if random_search is not None:
        with (folder / "random_search.csv").open(
            "x", encoding="utf-8", newline="",
        ) as stream:
            fields = [
                "simulation", "final_exploitability", "best_exploitability",
                "reward", "selected_tree_depth", "gamma_schedule",
            ]
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for row in random_search["trace"]:
                saved_row = dict(row)
                saved_row["gamma_schedule"] = json.dumps(row["gamma_schedule"])
                writer.writerow(saved_row)

    training_series = {
        "DDCFR": result["training"]["ddcfr"]["history"],
        "DDCFR+MCTS": result["training"]["mcts"]["history"],
    }
    save_convergence_plot(
        convergence, folder / "convergence.png", "KuhnPoker convergence",
    )
    save_gamma_plot(
        training_series, folder / "gamma.png", "KuhnPoker gamma by iteration",
    )
    save_parameter_plot(
        training_series, "alpha", folder / "alpha.png", "KuhnPoker alpha by iteration",
    )
    save_parameter_plot(
        training_series, "beta", folder / "beta.png", "KuhnPoker beta by iteration",
    )
    if search_trace:
        save_search_plot(
            search_trace,
            result["training"]["ddcfr"]["exploitability"],
            folder / "mcts_search.png",
            "Best exploitability found by MCTS",
        )

    if experiment_start is not None:
        result["timing"]["experiment_total_seconds"] = (
            time.perf_counter() - experiment_start
        )
    saved_result = dict(result)
    saved_result["mcts_search"] = {
        key: value for key, value in result["mcts_search"].items() if key != "trace"
    }
    if result.get("random_search") is not None:
        saved_result["random_search"] = {
            key: value
            for key, value in result["random_search"].items()
            if key != "trace"
        }
    _write_json(folder / "result.json", saved_result)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Compare learned DDCFR with DDCFR using a precomputed MCTS gamma schedule."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--iterations", type=positive_int, default=1000)
    parser.add_argument("--tau", type=positive_int, default=20)
    parser.add_argument("--simulations", type=positive_int, default=76,
                        help="total complete MCTS schedule rollouts")
    parser.add_argument("--simulation-budget", type=nonnegative_int, default=76000,
                        help="total simulated CFR iterations; 0=unlimited; only complete rollouts count")
    parser.add_argument("--eval-interval", type=positive_int, default=5,
                        help="record baseline and production exploitability every N iterations and at the end")
    parser.add_argument("--seed", type=nonnegative_int, default=0,
                        help="seed used for the existing DDCFR environment")
    parser.add_argument("--mcts-seed", type=nonnegative_int, default=0,
                        help="MCTS rollout/expansion seed; omit for fresh randomness")
    parser.add_argument("--baseline", choices=["learned", "fixed"], default="learned",
                        help="learned DDCFR or fixed parameters (1.5, 0, 2)")
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "model.pkl",
                        help="ES checkpoint used by the learned DDCFR baseline")
    parser.add_argument("--gamma-range", type=float, nargs=2, default=DEFAULT_BEST_GAMMA_RANGE,
                        metavar=("MIN", "MAX"), help="MCTS-only gamma candidate range")
    parser.add_argument("--gamma-step", type=positive_float, default=1.0,
                        help="spacing between MCTS gamma candidates")
    parser.add_argument("--gamma-candidate-values-file", type=Path, default=None,
                        help="JSON list of explicit, possibly irregular MCTS gamma candidates")
    parser.add_argument("--use-gamma-grid", action="store_true",
                        help="generate an evenly spaced grid with --gamma-range/--gamma-step")
    parser.add_argument("--gamma-candidate-policy",
                        choices=GAMMA_CANDIDATE_POLICY_NAMES,
                        default="schedule_band_2",
                        help=(
                            "depth-aware gamma candidate policy; default selects "
                            "the two candidates nearest the tuned center schedule"
                        ))
    parser.add_argument("--candidate-policy-schedule", type=Path, default=None,
                        help="center schedule required by schedule-based candidate policies")
    parser.add_argument("--exploration-constant", type=float, default=math.sqrt(2),
                        help="UCB1 exploration coefficient")
    parser.add_argument("--random-simulations", type=nonnegative_int, default=0,
                        help="also evaluate this many random schedules as a matched-budget comparison; 0=off")
    parser.add_argument("--gamma-schedule", type=Path, default=None,
                        help="load a saved gamma_schedule.json and skip MCTS search")
    parser.add_argument("--output", type=Path,
                        help="save result JSON/CSV and graphs to a new directory")
    args = parser.parse_args(argv)

    if (
        args.candidate_policy_schedule is None
        and args.iterations == 1000
        and args.tau == 20
        and args.gamma_candidate_policy.startswith(("schedule_band_", "schedule_neighborhood_"))
    ):
        args.candidate_policy_schedule = DEFAULT_BEST_CENTER_PATH

    if args.baseline == "learned" and not args.model.is_file():
        parser.error(f"model not found: {args.model}")
    if args.output is None:
        run_name = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        args.output = DEFAULT_OUTPUT_ROOT / run_name
    if args.output.exists():
        parser.error(f"--output must be a new directory: {args.output}")
    if (
        not math.isfinite(args.gamma_range[0])
        or not math.isfinite(args.gamma_range[1])
        or args.gamma_range[0] > args.gamma_range[1]
    ):
        parser.error("--gamma-range must have finite MIN <= MAX")
    if not math.isfinite(args.exploration_constant) or args.exploration_constant < 0:
        parser.error("--exploration-constant must be finite and nonnegative")
    if args.use_gamma_grid and args.gamma_candidate_values_file is not None:
        parser.error("--use-gamma-grid cannot be combined with --gamma-candidate-values-file")
    try:
        if args.gamma_candidate_values_file is not None:
            gamma_candidates = load_gamma_candidate_values(args.gamma_candidate_values_file)
        elif (
            not args.use_gamma_grid
            and tuple(args.gamma_range) == DEFAULT_BEST_GAMMA_RANGE
            and args.gamma_candidate_policy == "schedule_band_2"
        ):
            gamma_candidates = load_gamma_candidate_values(DEFAULT_BEST_CANDIDATES_PATH)
        else:
            gamma_candidates = generate_gamma_candidates(args.gamma_range, args.gamma_step)
        if any(
            value < args.gamma_range[0] or value > args.gamma_range[1]
            for value in gamma_candidates
        ):
            raise ValueError("gamma candidate values must fall inside --gamma-range")
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.error(f"invalid gamma candidates: {error}")
    policy_center_schedule = None
    if args.candidate_policy_schedule is not None:
        try:
            policy_center_schedule = load_candidate_policy_schedule(
                args.candidate_policy_schedule,
                math.ceil(args.iterations / args.tau),
            )
        except (OSError, ValueError, json.JSONDecodeError) as error:
            parser.error(f"cannot load candidate policy schedule: {error}")
    if (
        args.gamma_schedule is None
        and args.gamma_candidate_policy.startswith(("schedule_neighborhood_", "schedule_band_"))
        and policy_center_schedule is None
    ):
        parser.error("schedule-based candidate policies require --candidate-policy-schedule")
    if args.simulation_budget == 0:
        args.simulation_budget = None
    elif args.simulation_budget is not None and args.simulation_budget < args.iterations:
        parser.error("--simulation-budget must fund at least one full rollout, or be 0")

    experiment_start = time.perf_counter()
    logger = Logger(writer_strings=[])
    try:
        baseline_solver, ddcfr_training = train_ddcfr(args, logger)
        baseline_schedules = {
            "baseline_alpha_schedule": ddcfr_training["baseline_alpha_schedule"],
            "baseline_beta_schedule": ddcfr_training["baseline_beta_schedule"],
            "baseline_gamma_schedule": ddcfr_training["baseline_gamma_schedule"],
        }
        if args.mcts_seed is None and args.gamma_schedule is None:
            args.mcts_seed = secrets.randbits(128)

        solver_factory = lambda: _solver_factory(args.iterations, logger)
        random_search = None
        mcts_search_seconds = 0.0
        random_search_seconds = None
        if args.gamma_schedule is None:
            mcts_search_start = time.perf_counter()
            mcts = GammaScheduleMCTS(
                iterations=args.iterations,
                tau=args.tau,
                gamma_candidates=gamma_candidates,
                alpha_schedule=baseline_schedules["baseline_alpha_schedule"],
                beta_schedule=baseline_schedules["baseline_beta_schedule"],
                solver_factory=solver_factory,
                reference_exploitability=ddcfr_training["exploitability"],
                simulations=args.simulations,
                exploration_constant=args.exploration_constant,
                seed=args.mcts_seed,
                simulation_budget=args.simulation_budget,
                candidate_policy=create_gamma_candidate_policy(
                    args.gamma_candidate_policy,
                    center_schedule=policy_center_schedule,
                ),
                candidate_policy_name=args.gamma_candidate_policy,
            )
            mcts_search = mcts.search()
            gamma_schedule = mcts_search["best_gamma_schedule"]
            mcts_search_seconds = time.perf_counter() - mcts_search_start
            if args.random_simulations:
                random_search_start = time.perf_counter()
                matched_random_simulations = min(
                    args.random_simulations,
                    mcts_search["simulations_completed"],
                )
                random_search = run_random_schedule_search(
                    iterations=args.iterations,
                    tau=args.tau,
                    gamma_candidates=gamma_candidates,
                    alpha_schedule=baseline_schedules["baseline_alpha_schedule"],
                    beta_schedule=baseline_schedules["baseline_beta_schedule"],
                    solver_factory=solver_factory,
                    reference_exploitability=ddcfr_training["exploitability"],
                    simulations=matched_random_simulations,
                    seed=args.mcts_seed + 1,
                )
                random_search_seconds = time.perf_counter() - random_search_start
        else:
            try:
                gamma_schedule, saved_best_exploitability = load_saved_schedule(
                    args.gamma_schedule,
                    args.iterations,
                    args.tau,
                    baseline_schedules,
                )
            except (OSError, ValueError, json.JSONDecodeError) as error:
                parser.error(f"cannot load gamma schedule: {error}")
            mcts_search = {
                "best_gamma_schedule": gamma_schedule,
                "best_exploitability": saved_best_exploitability,
                "reference_exploitability": ddcfr_training["exploitability"],
                "simulations_requested": 0,
                "simulations_completed": 0,
                "simulation_budget": args.simulation_budget,
                "simulated_iterations": 0,
                "tree_depth": math.ceil(args.iterations / args.tau),
                "max_expanded_depth": 0,
                "nodes_created": 0,
                "exploration_constant": args.exploration_constant,
                "candidate_policy": args.gamma_candidate_policy,
                "reward_definition": "loaded saved schedule; no MCTS search",
                "root_stats": [],
                "trace": [],
                "loaded_from": str(args.gamma_schedule),
            }
        production_solver, mcts_training = run_scheduled_cfr(
            iterations=args.iterations,
            tau=args.tau,
            alpha_schedule=baseline_schedules["baseline_alpha_schedule"],
            beta_schedule=baseline_schedules["baseline_beta_schedule"],
            gamma_schedule=gamma_schedule,
            solver_factory=solver_factory,
            eval_interval=args.eval_interval,
        )
        if mcts_search["best_exploitability"] is not None and not math.isclose(
            mcts_search["best_exploitability"],
            mcts_training["exploitability"],
            rel_tol=1e-10,
            abs_tol=1e-12,
        ):
            raise RuntimeError(
                "production CFR does not reproduce the saved/search rollout result"
            )
        mcts_training["search_best_exploitability"] = mcts_search["best_exploitability"]
        mcts_training["search_production_match"] = (
            mcts_search["best_exploitability"] is None
            or math.isclose(
                mcts_search["best_exploitability"],
                mcts_training["exploitability"],
                rel_tol=1e-10,
                abs_tol=1e-12,
            )
        )

        if any(
            left["alpha"] != right["alpha"] or left["beta"] != right["beta"]
            for left, right in zip(ddcfr_training["history"], mcts_training["history"])
        ):
            raise RuntimeError("baseline and DDCFR+MCTS alpha/beta schedules differ")

        timing = {
            "baseline_seconds": ddcfr_training["seconds"],
            "mcts_search_seconds": mcts_search_seconds,
            "random_search_seconds": random_search_seconds,
            "production_cfr_seconds": mcts_training["seconds"],
            "mcts_and_production_seconds": mcts_search_seconds + mcts_training["seconds"],
            "comparison_pipeline_seconds": (
                ddcfr_training["seconds"] + mcts_search_seconds + mcts_training["seconds"]
            ),
        }
        # Random-search time is reported separately and not folded into the
        # DDCFR+MCTS algorithm runtime.
        if random_search_seconds is not None:
            timing["comparison_pipeline_seconds"] += random_search_seconds
        timing["experiment_total_seconds"] = time.perf_counter() - experiment_start
        comparison = compare_exploitability(
            ddcfr_training["exploitability"], mcts_training["exploitability"],
        )
        schedules = {
            "iterations": args.iterations,
            "tau": args.tau,
            **baseline_schedules,
            "best_gamma_schedule": gamma_schedule,
            "best_gamma_by_iteration": [
                gamma_schedule[index // args.tau]
                for index in range(args.iterations)
            ],
            "best_exploitability": mcts_training["exploitability"],
        }
        config = {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        }
        config["game"] = "KuhnPoker"
        result = {
            "config": config,
            "training": {
                "ddcfr": ddcfr_training,
                "mcts": mcts_training,
            },
            "mcts_search": mcts_search,
            "random_search": random_search,
            "schedules": schedules,
            "timing": timing,
            "comparison": comparison,
        }

        print_search_summary(mcts_search, gamma_candidates, args.tau, args.iterations, random_search)
        print_metrics(comparison)
        save_results(args.output, result, experiment_start=experiment_start)
        print_timing(timing)
        return result
    finally:
        logger.close()


if __name__ == "__main__":
    main()
