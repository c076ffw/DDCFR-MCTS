"""MCTS over complete, precomputed DDCFR gamma schedules."""

import math
import random
from numbers import Integral


class GammaScheduleNode:
    """One lazily expanded gamma choice in the schedule tree."""

    def __init__(self, depth, gamma, parent, gamma_candidates, tree_depth):
        self.depth = depth
        self.gamma = gamma
        self.parent = parent
        self.children = {}
        self.unexpanded_gamma = (
            list(gamma_candidates) if depth < tree_depth else []
        )
        self.visits = 0
        self.reward_sum = 0.0

    @property
    def mean_reward(self):
        if self.visits == 0:
            return 0.0
        return self.reward_sum / self.visits


class GammaScheduleMCTS:
    """Search full gamma schedules using terminal exploitability as reward.

    Each rollout builds a fresh solver and runs the complete CFR horizon. The
    MCTS tree stores only choices and statistics, so rollouts cannot share CFR
    state. Alpha and beta are fixed per-iteration schedules supplied by the
    baseline DDCFR run.
    """

    def __init__(
        self,
        *,
        iterations,
        tau,
        gamma_candidates,
        alpha_schedule,
        beta_schedule,
        solver_factory,
        reference_exploitability,
        simulations,
        exploration_constant=math.sqrt(2),
        seed=0,
        simulation_budget=None,
        candidate_policy=None,
        candidate_policy_name=None,
        initial_schedules=None,
    ):
        for name, value, minimum in (
            ("iterations", iterations, 1),
            ("tau", tau, 1),
            ("simulations", simulations, 1),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or value < minimum
            ):
                raise ValueError(f"{name} must be an integer >= {minimum}.")
        if simulation_budget is not None and (
            isinstance(simulation_budget, bool)
            or not isinstance(simulation_budget, Integral)
            or simulation_budget < iterations
        ):
            raise ValueError(
                "simulation_budget must be at least one full rollout "
                "(iterations) or None."
            )
        if not math.isfinite(exploration_constant) or exploration_constant < 0:
            raise ValueError("exploration_constant must be finite and nonnegative.")
        if not gamma_candidates:
            raise ValueError("gamma_candidates must not be empty.")
        if len(set(gamma_candidates)) != len(gamma_candidates):
            raise ValueError("gamma_candidates must be unique.")
        if not all(math.isfinite(value) for value in gamma_candidates):
            raise ValueError("gamma_candidates must be finite.")
        if len(alpha_schedule) != iterations or len(beta_schedule) != iterations:
            raise ValueError("alpha_schedule and beta_schedule must match iterations.")
        if not all(math.isfinite(value) for value in alpha_schedule):
            raise ValueError("alpha_schedule values must be finite.")
        if not all(math.isfinite(value) for value in beta_schedule):
            raise ValueError("beta_schedule values must be finite.")
        if not math.isfinite(reference_exploitability) or reference_exploitability < 0:
            raise ValueError("reference_exploitability must be finite and nonnegative.")
        if not callable(solver_factory):
            raise ValueError("solver_factory must be callable.")

        self.iterations = iterations
        self.tau = tau
        self.tree_depth = math.ceil(iterations / tau)
        self.gamma_candidates = tuple(float(value) for value in gamma_candidates)
        self.alpha_schedule = tuple(float(value) for value in alpha_schedule)
        self.beta_schedule = tuple(float(value) for value in beta_schedule)
        self.solver_factory = solver_factory
        # The floor keeps the normalization fixed and finite if calc_conv is 0.
        self.reference_exploitability = max(float(reference_exploitability), 1e-12)
        self.simulations = simulations
        self.exploration_constant = float(exploration_constant)
        self.random = random.Random(seed)
        self.seed = seed
        self.simulation_budget = simulation_budget
        if candidate_policy is not None and not callable(candidate_policy):
            raise ValueError("candidate_policy must be callable or None.")
        self.candidate_policy = candidate_policy
        self.candidate_policy_name = (
            candidate_policy_name
            or getattr(candidate_policy, "policy_name", None)
            or "all"
        )
        self.initial_schedules = tuple(
            tuple(float(value) for value in schedule)
            for schedule in (initial_schedules or ())
        )

    def _candidate_choices(self, depth, previous_gamma):
        if self.candidate_policy is None:
            return list(self.gamma_candidates)
        choices = list(self.candidate_policy(
            depth,
            previous_gamma,
            self.gamma_candidates,
            self.tree_depth,
        ))
        if not choices:
            raise ValueError(
                f"candidate policy returned no options at depth {depth}"
            )
        if len(set(choices)) != len(choices):
            raise ValueError(
                f"candidate policy returned duplicate options at depth {depth}"
            )
        if any(value not in self.gamma_candidates for value in choices):
            raise ValueError(
                f"candidate policy returned an unknown gamma at depth {depth}"
            )
        return choices

    def search(self):
        """Return the best fully evaluated schedule and diagnostics."""
        simulation_limit = self.simulations
        if self.simulation_budget is not None:
            simulation_limit = min(
                simulation_limit, self.simulation_budget // self.iterations,
            )
        if simulation_limit < 1:
            raise ValueError("simulation budget cannot fund a complete rollout.")

        root = GammaScheduleNode(
            depth=0,
            gamma=None,
            parent=None,
            gamma_candidates=self._candidate_choices(0, None),
            tree_depth=self.tree_depth,
        )
        self.root = root
        nodes_created = 1
        max_expanded_depth = 0
        best_schedule = None
        best_exploitability = float("inf")
        trace = []

        if len(self.initial_schedules) > simulation_limit:
            raise ValueError("initial_schedules cannot exceed the rollout budget")

        # Seed complete schedules as ordinary evaluated rollouts. They enter
        # the same tree statistics and consume the same fixed rollout budget.
        for simulation, schedule in enumerate(self.initial_schedules, start=1):
            if len(schedule) != self.tree_depth:
                raise ValueError("an initial gamma schedule has the wrong depth")
            node = root
            path = [root]
            previous_gamma = None
            for depth, gamma in enumerate(schedule):
                if not math.isfinite(gamma):
                    raise ValueError("initial gamma schedules must be finite")
                if gamma not in self._candidate_choices(depth, previous_gamma):
                    raise ValueError(
                        "an initial gamma schedule contains a value not allowed "
                        f"by the candidate policy at depth {depth}"
                    )
                child = node.children.get(gamma)
                if child is None:
                    if gamma in node.unexpanded_gamma:
                        node.unexpanded_gamma.remove(gamma)
                    child = GammaScheduleNode(
                        depth=depth + 1,
                        gamma=gamma,
                        parent=node,
                        gamma_candidates=(
                            self._candidate_choices(depth + 1, gamma)
                            if depth + 1 < self.tree_depth else []
                        ),
                        tree_depth=self.tree_depth,
                    )
                    node.children[gamma] = child
                    nodes_created += 1
                    max_expanded_depth = max(max_expanded_depth, child.depth)
                node = child
                path.append(node)
                previous_gamma = gamma

            final_exploitability = self._evaluate(schedule)
            reward = (
                self.reference_exploitability - final_exploitability
            ) / self.reference_exploitability
            for item in path:
                item.visits += 1
                item.reward_sum += reward
            if final_exploitability < best_exploitability:
                best_exploitability = final_exploitability
                best_schedule = list(schedule)
            trace.append({
                "simulation": simulation,
                "final_exploitability": final_exploitability,
                "best_exploitability": best_exploitability,
                "reward": reward,
                "gamma_schedule": list(schedule),
                "selected_tree_depth": path[-1].depth,
                "initial_schedule": True,
            })

        for simulation in range(len(self.initial_schedules) + 1, simulation_limit + 1):
            node = root
            path = [root]

            while node.depth < self.tree_depth:
                if node.unexpanded_gamma:
                    gamma_index = self.random.randrange(len(node.unexpanded_gamma))
                    gamma = node.unexpanded_gamma.pop(gamma_index)
                    child = GammaScheduleNode(
                        depth=node.depth + 1,
                        gamma=gamma,
                        parent=node,
                        gamma_candidates=(
                            self._candidate_choices(node.depth + 1, gamma)
                            if node.depth + 1 < self.tree_depth else []
                        ),
                        tree_depth=self.tree_depth,
                    )
                    node.children[gamma] = child
                    nodes_created += 1
                    max_expanded_depth = max(max_expanded_depth, child.depth)
                    node = child
                    path.append(node)
                    break

                node = self._select_child(node)
                path.append(node)

            selected_prefix = [item.gamma for item in path[1:]]
            gamma_schedule = self._complete_rollout(selected_prefix)
            final_exploitability = self._evaluate(gamma_schedule)
            reward = (
                self.reference_exploitability - final_exploitability
            ) / self.reference_exploitability

            for item in path:
                item.visits += 1
                item.reward_sum += reward

            if final_exploitability < best_exploitability:
                best_exploitability = final_exploitability
                best_schedule = list(gamma_schedule)
            trace.append({
                "simulation": simulation,
                "final_exploitability": final_exploitability,
                "best_exploitability": best_exploitability,
                "reward": reward,
                "gamma_schedule": list(gamma_schedule),
                "selected_tree_depth": path[-1].depth,
                "initial_schedule": False,
            })

        return {
            "best_gamma_schedule": best_schedule,
            "best_exploitability": best_exploitability,
            "reference_exploitability": self.reference_exploitability,
            "simulations_requested": self.simulations,
            "simulations_completed": simulation_limit,
            "initial_schedules_evaluated": len(self.initial_schedules),
            "simulation_budget": self.simulation_budget,
            "simulated_iterations": simulation_limit * self.iterations,
            "tree_depth": self.tree_depth,
            "max_expanded_depth": max_expanded_depth,
            "nodes_created": nodes_created,
            "exploration_constant": self.exploration_constant,
            "seed": self.seed,
            "candidate_policy": self.candidate_policy_name,
            "reward_definition": "(reference_exploitability - final_exploitability) / reference_exploitability",
            "root_stats": [
                {
                    "gamma": child.gamma,
                    "visits": child.visits,
                    "mean_reward": child.mean_reward,
                }
                for child in sorted(
                    root.children.values(),
                    key=lambda item: (item.visits, item.mean_reward),
                    reverse=True,
                )
            ],
            "trace": trace,
        }

    def _complete_rollout(self, selected_prefix):
        """Complete the selected tree path using the rollout policy.

        Kept as a separate method so alternative rollout policies can be
        introduced without changing selection, evaluation, or backpropagation.
        """
        schedule = list(selected_prefix)
        while len(schedule) < self.tree_depth:
            previous_gamma = schedule[-1] if schedule else None
            choices = self._candidate_choices(
                len(schedule), previous_gamma,
            )
            schedule.append(self.random.choice(choices))
        return schedule

    def _select_child(self, node):
        """Select a visited child with UCB1; unvisited children win first."""
        best_child = None
        best_score = -float("inf")
        parent_visits = max(1, node.visits)
        for child in node.children.values():
            if child.visits == 0:
                score = float("inf")
            else:
                score = child.mean_reward + self.exploration_constant * math.sqrt(
                    math.log(parent_visits) / child.visits
                )
            if score > best_score:
                best_score = score
                best_child = child
        if best_child is None:
            raise RuntimeError("cannot select a child from an unexpanded node")
        return best_child

    def _evaluate(self, gamma_schedule):
        solver = self.solver_factory()
        if solver.num_iterations != 0:
            raise ValueError("solver_factory must return a fresh solver at iteration 0.")
        for iteration in range(self.iterations):
            gamma = gamma_schedule[iteration // self.tau]
            solver.num_iterations += 1
            solver.iteration(
                alpha=self.alpha_schedule[iteration],
                beta=self.beta_schedule[iteration],
                gamma=gamma,
            )
        if solver.num_iterations != self.iterations:
            raise RuntimeError("rollout did not complete the requested horizon")
        return float(solver.calc_conv())


def run_random_schedule_search(
    *,
    iterations,
    tau,
    gamma_candidates,
    alpha_schedule,
    beta_schedule,
    solver_factory,
    reference_exploitability,
    simulations,
    seed,
):
    """Evaluate random full schedules as a matched-budget comparison."""
    rng = random.Random(seed)
    tree_depth = math.ceil(iterations / tau)
    reference = max(float(reference_exploitability), 1e-12)
    best_schedule = None
    best_exploitability = float("inf")
    trace = []
    for simulation in range(1, simulations + 1):
        schedule = [rng.choice(gamma_candidates) for _ in range(tree_depth)]
        solver = solver_factory()
        if solver.num_iterations != 0:
            raise ValueError("solver_factory must return a fresh solver at iteration 0.")
        for iteration in range(iterations):
            solver.num_iterations += 1
            solver.iteration(
                alpha=alpha_schedule[iteration],
                beta=beta_schedule[iteration],
                gamma=schedule[iteration // tau],
            )
        final_exploitability = float(solver.calc_conv())
        reward = (reference - final_exploitability) / reference
        if final_exploitability < best_exploitability:
            best_exploitability = final_exploitability
            best_schedule = list(schedule)
        trace.append({
            "simulation": simulation,
            "final_exploitability": final_exploitability,
            "best_exploitability": best_exploitability,
            "reward": reward,
            "gamma_schedule": list(schedule),
            "selected_tree_depth": tree_depth,
        })
    return {
        "best_gamma_schedule": best_schedule,
        "best_exploitability": best_exploitability,
        "reference_exploitability": reference,
        "simulations_requested": simulations,
        "simulations_completed": simulations,
        "simulated_iterations": simulations * iterations,
        "tree_depth": tree_depth,
        "trace": trace,
        "seed": seed,
    }
