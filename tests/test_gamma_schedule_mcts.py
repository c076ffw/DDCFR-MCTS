import unittest

from ddcfr.mcts.gamma_schedule_mcts import (
    GammaScheduleMCTS,
    run_random_schedule_search,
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
        expected = self.target[(self.num_iterations - 1) // 20]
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


if __name__ == "__main__":
    unittest.main()
