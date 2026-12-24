import csv
import json
from pathlib import Path
import tempfile
import unittest

from ddcfr.utils.logger import Logger
from ddcfr.mcts.gamma_candidates import generate_gamma_candidate_config
from scripts import play_ddcfr_vs_mcts as runner


class GammaScheduleRunnerTest(unittest.TestCase):
    def test_candidate_range_and_count_include_endpoints_when_linear(self):
        self.assertEqual(
            generate_gamma_candidate_config(25.0, 30.0, 6, "linear")["gamma_candidates"],
            [25.0, 26.0, 27.0, 28.0, 29.0, 30.0],
        )
        self.assertEqual(
            generate_gamma_candidate_config(25.0, 30.0, 3, "linear")["gamma_candidates"],
            [25.0, 27.5, 30.0],
        )

    def test_fixed_baseline_runs_presearch_and_writes_full_result(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "run"
            result = runner.main([
                "--baseline", "fixed",
                "--alpha-beta-policy", "learned",
                "--iterations", "65",
                "--tau", "20",
                "--simulations", "8",
                "--simulation-budget", "130",
                "--gamma-range", "25", "30",
                "--gamma-count", "6",
                "--gamma-spacing", "linear",
                "--eval-interval", "5",
                "--seed", "3",
                "--mcts-seed", "11",
                "--output", str(output),
            ])

            self.assertEqual(result["mcts_search"]["tree_depth"], 4)
            self.assertEqual(result["mcts_search"]["simulations_requested"], 8)
            self.assertEqual(result["mcts_search"]["simulations_completed"], 2)
            self.assertEqual(result["mcts_search"]["simulated_iterations"], 130)
            self.assertEqual(result["mcts_search"]["tree_depth"], 4)
            self.assertEqual(result["mcts_search"]["gamma_phase_policy"], "three_phase")
            self.assertEqual(
                result["mcts_search"]["gamma_phase_candidates"],
                {"early": [29.0, 30.0],
                 "middle": [27.0, 28.0],
                 "late": [25.0, 26.0]},
            )
            self.assertLessEqual(result["mcts_search"]["max_reached_depth"], 4)
            self.assertEqual(result["mcts_search"]["gamma_candidates"],
                             [25.0, 26.0, 27.0, 28.0, 29.0, 30.0])
            self.assertEqual(len(result["mcts_search"]["best_gamma_schedule"]), 4)
            self.assertEqual(len(result["schedules"]["best_gamma_schedule"]), 4)
            chosen = result["schedules"]["best_gamma_schedule"]
            self.assertTrue(all(value in (29.0, 30.0) for value in chosen[:2]))
            self.assertTrue(chosen[2] in (27.0, 28.0))
            self.assertTrue(chosen[3] in (25.0, 26.0))
            self.assertEqual(len(result["schedules"]["best_gamma_by_iteration"]), 65)
            self.assertEqual(
                [row["node_count"] for row in result["mcts_search"]["depth_summary"]],
                [1] + [len(rows) for rows in result["mcts_search"]["depth_stats"][1:]],
            )
            self.assertTrue(result["training"]["mcts"]["search_production_match"])

            baseline_rows = result["training"]["ddcfr"]["history"]
            mcts_rows = result["training"]["mcts"]["history"]
            self.assertEqual(len(baseline_rows), 65)
            self.assertEqual(len(mcts_rows), 65)
            self.assertEqual(
                [(row["alpha"], row["beta"]) for row in baseline_rows],
                [(row["alpha"], row["beta"]) for row in mcts_rows],
            )
            self.assertEqual(
                [row["gamma"] for row in mcts_rows[-5:]],
                [result["schedules"]["best_gamma_schedule"][-1]] * 5,
            )

            for filename in (
                "result.json", "training.csv", "convergence.csv",
                "gamma_schedule.json", "mcts_search.csv", "convergence.png",
                "gamma.png", "alpha.png", "beta.png", "mcts_search.png",
            ):
                self.assertTrue((output / filename).is_file(), filename)
            with (output / "training.csv").open(newline="") as stream:
                training_rows = list(csv.DictReader(stream))
            self.assertEqual(len(training_rows), 130)
            saved_schedule = json.loads((output / "gamma_schedule.json").read_text())
            self.assertEqual(saved_schedule["alpha_beta_policy"], "learned")
            self.assertEqual(
                saved_schedule["best_gamma_schedule"],
                result["schedules"]["best_gamma_schedule"],
            )
            self.assertEqual(saved_schedule["gamma_phase_policy"], "three_phase")
            self.assertEqual(
                saved_schedule["gamma_phase_candidates"],
                result["mcts_search"]["gamma_phase_candidates"],
            )

    def test_saved_schedule_replays_without_running_mcts(self):
        with tempfile.TemporaryDirectory() as temporary:
            first_output = Path(temporary) / "first"
            first = runner.main([
                "--baseline", "fixed", "--iterations", "25", "--tau", "10",
                "--simulations", "3", "--mcts-seed", "4",
                "--output", str(first_output),
            ])
            schedules = first["schedules"]
            self.assertEqual(schedules["alpha_beta_policy"], "hs")
            for t, row in enumerate(first["training"]["mcts"]["history"], start=1):
                self.assertAlmostEqual(row["alpha"], 1 + (3 / 25) * t)
                self.assertAlmostEqual(row["beta"], -1 - (2 / 25) * t)
                self.assertEqual(schedules["mcts_alpha_schedule"][t - 1], row["alpha"])
                self.assertEqual(schedules["mcts_beta_schedule"][t - 1], row["beta"])

            replay_output = Path(temporary) / "replay"
            replay = runner.main([
                "--baseline", "fixed", "--iterations", "25", "--tau", "10",
                "--gamma-schedule", str(first_output / "gamma_schedule.json"),
                "--output", str(replay_output),
            ])

            self.assertEqual(replay["mcts_search"]["simulations_completed"], 0)
            self.assertEqual(
                replay["schedules"]["best_gamma_schedule"],
                first["schedules"]["best_gamma_schedule"],
            )
            self.assertEqual(
                replay["training"]["mcts"]["exploitability"],
                first["training"]["mcts"]["exploitability"],
            )

    def test_learned_baseline_keeps_previous_result_and_range(self):
        from argparse import Namespace

        arguments = Namespace(
            baseline="learned",
            iterations=1000,
            tau=20,
            eval_interval=5,
            seed=0,
            model=runner.ROOT / "models" / "model.pkl",
        )
        logger = Logger(writer_strings=[])
        try:
            baseline_solver, training = runner.train_ddcfr(arguments, logger)
            _, replay = runner.run_scheduled_cfr(
                iterations=arguments.iterations,
                tau=1,
                alpha_schedule=training["baseline_alpha_schedule"],
                beta_schedule=training["baseline_beta_schedule"],
                gamma_schedule=training["baseline_gamma_schedule"],
                solver_factory=lambda: runner._solver_factory(
                    arguments.iterations, logger,
                ),
                eval_interval=1,
            )
        finally:
            logger.close()

        self.assertEqual(training["iterations"], 1000)
        self.assertEqual(len(training["baseline_alpha_schedule"]), 1000)
        self.assertEqual(len(training["baseline_beta_schedule"]), 1000)
        self.assertEqual(len(training["baseline_gamma_schedule"]), 1000)
        self.assertAlmostEqual(
            training["exploitability"], 4.020942817872797e-05, delta=1e-12,
        )
        self.assertAlmostEqual(
            replay["exploitability"], training["exploitability"], delta=1e-12,
        )
        self.assertEqual(
            [row["exploitability"] for row in replay["convergence_history"]],
            [float(value) for value in baseline_solver.conv_history],
        )
        self.assertTrue(all(0.0 <= gamma <= 5.0
                            for gamma in training["baseline_gamma_schedule"]))


if __name__ == "__main__":
    unittest.main()
