import unittest

from ddcfr.mcts.gamma_schedule_mcts import (
    GammaScheduleMCTS,
    run_random_schedule_search,
    split_gamma_candidates_into_phases,
    split_tree_depth_into_phases,
)


class ObjectiveSolver:
    instances = []
    target = [25.0, 29.0, 26.0]

    def __init__(self):
        self.num_iterations = 0
        self.error = 0.0
        self.actions = []
        type(self).instances.append(self)

    def iteration(self, alpha, beta, gamma):
        self.actions.append((alpha, beta, gamma, self.num_iterations))
        expected = self.target[((self.num_iterations - 1) // 20) % len(self.target)]
        self.error += (gamma - expected) ** 2

    def calc_conv(self):
        return 1.0 + self.error


class GammaScheduleMCTSTest(unittest.TestCase):
    def setUp(self):
        ObjectiveSolver.instances = []
        self.iterations = 60
        self.tau = 20
        self.candidates = [25, 26, 27, 28, 29, 30]
        self.alpha = [1.5] * self.iterations
        self.beta = [0.0] * self.iterations

    def make_search(self, **overrides):
        options = {
            "iterations": self.iterations,
            "tau": self.tau,
            "gamma_candidates": self.candidates,
            "alpha_schedule": self.alpha,
            "beta_schedule": self.beta,
            "solver_factory": ObjectiveSolver,
            "reference_exploitability": 2.0,
            "simulations": 60,
            "seed": 7,
        }
        options.update(overrides)
        return GammaScheduleMCTS(**options)

    def test_tree_depth_complete_schedules_and_six_lazy_children(self):
        search = self.make_search(simulations=80)
        result = search.search()

        self.assertEqual(result["tree_depth"], 3)
        self.assertEqual(len(result["best_gamma_schedule"]), 3)
        self.assertEqual(result["simulations_completed"], 80)
        self.assertEqual(len(result["trace"]), 80)
        self.assertEqual(result["gamma_candidates"], [float(v) for v in self.candidates])
        self.assertEqual(result["max_reached_depth"], 3)
        self.assertEqual(result["nodes_created"], sum(
            len(rows) for rows in result["depth_stats"]
        ))
        self.assertEqual(
            [rows[0]["depth"] for rows in result["depth_stats"]],
            list(range(4)),
        )
        self.assertEqual(result["depth_stats"][0][0]["visits"], 80)
        self.assertTrue(all(
            len(row["gamma_schedule"]) == 3 for row in result["trace"]
        ))

        pending = [search.root]
        while pending:
            node = pending.pop()
            if node.depth < search.tree_depth:
                self.assertEqual(
                    len(node.children) + len(node.unexpanded_gamma),
                    len(self.candidates),
                )
            else:
                self.assertEqual(node.children, {})
                self.assertEqual(node.unexpanded_gamma, [])
            pending.extend(node.children.values())

        self.assertEqual(
            result["best_exploitability"],
            min(row["final_exploitability"] for row in result["trace"]),
        )

    def test_simulation_budget_counts_only_complete_rollouts(self):
        result = self.make_search(
            simulations=100, simulation_budget=125,
        ).search()

        self.assertEqual(result["simulations_completed"], 2)
        self.assertEqual(result["simulated_iterations"], 120)
        self.assertTrue(all(
            len(row["gamma_schedule"]) == 3 for row in result["trace"]
        ))

    def test_every_rollout_uses_fixed_ab_and_a_fresh_solver(self):
        result = self.make_search(simulations=4).search()

        self.assertEqual(len(ObjectiveSolver.instances), 4)
        for solver in ObjectiveSolver.instances:
            self.assertEqual(solver.num_iterations, self.iterations)
            self.assertEqual(len(solver.actions), self.iterations)
            self.assertEqual([row[0] for row in solver.actions], self.alpha)
            self.assertEqual([row[1] for row in solver.actions], self.beta)

    def test_seed_reproduces_search_and_random_search_uses_full_horizons(self):
        first = self.make_search(simulations=25).search()
        second = self.make_search(simulations=25).search()
        self.assertEqual(first["trace"], second["trace"])
        self.assertEqual(first["best_gamma_schedule"], second["best_gamma_schedule"])

        random_result = run_random_schedule_search(
            iterations=self.iterations,
            tau=self.tau,
            gamma_candidates=self.candidates,
            alpha_schedule=self.alpha,
            beta_schedule=self.beta,
            solver_factory=ObjectiveSolver,
            reference_exploitability=2.0,
            simulations=5,
            seed=7,
        )
        self.assertEqual(random_result["simulations_completed"], 5)
        self.assertTrue(all(
            len(row["gamma_schedule"]) == 3
            for row in random_result["trace"]
        ))

    def test_budget_smaller_than_one_full_rollout_is_rejected(self):
        with self.assertRaises(ValueError):
            self.make_search(simulation_budget=self.iterations - 1)

    def test_candidate_phase_split_keeps_all_values_and_balances_remainders(self):
        phases = split_gamma_candidates_into_phases(list(range(12)))
        self.assertEqual(phases["early"], [8.0, 9.0, 10.0, 11.0])
        self.assertEqual(phases["middle"], [4.0, 5.0, 6.0, 7.0])
        self.assertEqual(phases["late"], [0.0, 1.0, 2.0, 3.0])

        phases = split_gamma_candidates_into_phases([0, 1, 2, 3, 4])
        self.assertEqual([len(phases[name]) for name in ("early", "middle", "late")],
                         [2, 2, 1])
        self.assertEqual(
            sorted(phases["early"] + phases["middle"] + phases["late"]),
            [0.0, 1.0, 2.0, 3.0, 4.0],
        )
        self.assertEqual(len(set(
            phases["early"] + phases["middle"] + phases["late"]
        )), 5)

    def test_tree_phase_split_balances_depth_and_iteration_ranges(self):
        phases = split_tree_depth_into_phases(50, 20, 1000)
        self.assertEqual(
            [(row["start_depth"], row["end_depth"]) for row in phases],
            [(1, 17), (18, 34), (35, 50)],
        )
        self.assertEqual(
            [(row["start_iteration"], row["end_iteration"]) for row in phases],
            [(1, 340), (341, 680), (681, 1000)],
        )
        phases = split_tree_depth_into_phases(5, 20, 85)
        self.assertEqual([row["depth_count"] for row in phases], [2, 2, 1])
        self.assertEqual(phases[-1]["end_iteration"], 85)

    def test_three_phase_restricts_every_full_rollout_without_monotone_rule(self):
        candidates = list(range(9))
        search = self.make_search(
            iterations=100,
            tau=20,
            gamma_candidates=candidates,
            alpha_schedule=[1.5] * 100,
            beta_schedule=[0.0] * 100,
            simulations=80,
            gamma_phase_policy="three_phase",
        )
        result = search.search()

        self.assertEqual(
            result["gamma_phase_candidates"],
            {"early": [6.0, 7.0, 8.0],
             "middle": [3.0, 4.0, 5.0],
             "late": [0.0, 1.0, 2.0]},
        )
        self.assertEqual(
            [(row["start_depth"], row["end_depth"])
             for row in result["phase_summary"]],
            [(1, 2), (3, 4), (5, 5)],
        )
        for trace_row in result["trace"]:
            schedule = trace_row["gamma_schedule"]
            self.assertEqual(len(schedule), 5)
            self.assertTrue(all(value in (6.0, 7.0, 8.0) for value in schedule[:2]))
            self.assertTrue(all(value in (3.0, 4.0, 5.0) for value in schedule[2:4]))
            self.assertTrue(all(value in (0.0, 1.0, 2.0) for value in schedule[4:]))
        self.assertEqual(result["simulated_iterations"], 8000)
        self.assertEqual(len(result["depth_summary"]), 6)

        # The previous gamma does not narrow a phase's allowed values.
        self.assertEqual(search._candidate_choices(1, 8.0), [6.0, 7.0, 8.0])
        self.assertEqual(search._candidate_choices(1, 6.0), [6.0, 7.0, 8.0])

    def test_three_phase_requires_at_least_three_gamma_candidates(self):
        with self.assertRaisesRegex(ValueError, "at least 3"):
            self.make_search(
                gamma_candidates=[1.0, 2.0],
                gamma_phase_policy="three_phase",
            )

    def test_uniform_policy_matches_default_full_candidate_search(self):
        default = self.make_search(simulations=25).search()
        uniform = self.make_search(
            simulations=25, gamma_phase_policy="uniform",
        ).search()
        self.assertEqual(default["trace"], uniform["trace"])
        self.assertEqual(default["best_gamma_schedule"], uniform["best_gamma_schedule"])
        self.assertEqual(
            uniform["gamma_phase_candidates"],
            {name: [float(value) for value in self.candidates]
             for name in ("early", "middle", "late")},
        )


if __name__ == "__main__":
    unittest.main()
