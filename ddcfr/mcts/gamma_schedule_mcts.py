"""MCTS over complete, precomputed DDCFR gamma schedules."""

import math
import random
from numbers import Integral


GAMMA_PHASE_NAMES = ("early", "middle", "late")


def _balanced_phase_sizes(total):
    """Split a positive count evenly, assigning remainders early then middle."""
    quotient, remainder = divmod(total, 3)
    return {
        "early": quotient + (1 if remainder >= 1 else 0),
        "middle": quotient + (1 if remainder >= 2 else 0),
        "late": quotient,
    }


def split_gamma_candidates_into_phases(gamma_candidates):
    """Split sorted candidate values into high, middle, and low thirds.

    When the count is not divisible by three, the extra item is assigned to
    the early group first and then the middle group. Values are returned in
    ascending order within each group.
    """
    values = sorted(float(value) for value in gamma_candidates)
    if len(values) < 3:
        raise ValueError(
            "three_phase requires at least 3 gamma candidates"
        )
    if len(set(values)) != len(values):
        raise ValueError("gamma candidates must be unique for three_phase")

    sizes = _balanced_phase_sizes(len(values))
    late_count = sizes["late"]
    middle_count = sizes["middle"]
    early_count = sizes["early"]
    return {
        "early": values[-early_count:],
        "middle": values[late_count:late_count + middle_count],
        "late": values[:late_count],
    }


def split_tree_depth_into_phases(tree_depth, tau, iterations):
    """Return 1-based, near-equal depth and iteration ranges for 3 phases."""
    if isinstance(tree_depth, bool) or not isinstance(tree_depth, Integral) or tree_depth < 1:
        raise ValueError("tree_depth must be a positive integer")
    if isinstance(tau, bool) or not isinstance(tau, Integral) or tau < 1:
        raise ValueError("tau must be a positive integer")
    if isinstance(iterations, bool) or not isinstance(iterations, Integral) or iterations < 1:
        raise ValueError("iterations must be a positive integer")

    sizes = _balanced_phase_sizes(tree_depth)
    summaries = []
    next_depth = 1
    for name in GAMMA_PHASE_NAMES:
        count = sizes[name]
        if count:
            start_depth = next_depth
            end_depth = next_depth + count - 1
            start_iteration = (start_depth - 1) * tau + 1
            end_iteration = min(end_depth * tau, iterations)
            next_depth = end_depth + 1
        else:
            start_depth = None
            end_depth = None
            start_iteration = None
            end_iteration = None
        summaries.append({
            "phase": name,
            "depth_count": count,
            "start_depth": start_depth,
            "end_depth": end_depth,
            "start_iteration": start_iteration,
            "end_iteration": end_iteration,
        })
    return summaries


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
        gamma_phase_policy="uniform",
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
        if gamma_phase_policy not in ("uniform", "three_phase"):
            raise ValueError(
                "gamma_phase_policy must be 'uniform' or 'three_phase'"
            )
        self.gamma_phase_policy = gamma_phase_policy
        self.phase_depths = split_tree_depth_into_phases(
            self.tree_depth, tau, iterations,
        )
        if gamma_phase_policy == "three_phase":
            self.gamma_phase_candidates = split_gamma_candidates_into_phases(
                self.gamma_candidates,
            )
        else:
            self.gamma_phase_candidates = {
                phase: list(self.gamma_candidates)
                for phase in GAMMA_PHASE_NAMES
            }
        self.phase_summary = []
        for depth_summary in self.phase_depths:
            phase = depth_summary["phase"]
            values = self.gamma_phase_candidates[phase]
            self.phase_summary.append({
                **depth_summary,
                "gamma_candidates": list(values),
                "candidate_count": len(values),
                "gamma_min": min(values),
                "gamma_max": max(values),
                "gamma_mean": math.fsum(values) / len(values),
            })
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
        phase = next(
            row["phase"]
            for row in self.phase_depths
            if row["start_depth"] is not None
            and row["start_depth"] <= depth + 1 <= row["end_depth"]
        )
        phase_candidates = list(self.gamma_phase_candidates[phase])
        if self.candidate_policy is None:
            return phase_candidates
        choices = list(self.candidate_policy(
            depth,
            previous_gamma,
            phase_candidates,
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
        if any(value not in phase_candidates for value in choices):
            raise ValueError(
                f"candidate policy returned a gamma outside the phase set at depth {depth}"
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
        max_reached_depth = 0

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
            max_reached_depth = max(max_reached_depth, path[-1].depth)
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
            max_reached_depth = max(max_reached_depth, path[-1].depth)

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

        depth_stats = [[] for _ in range(self.tree_depth + 1)]
        pending = [(root, [])]
        while pending:
            node, prefix = pending.pop()
            depth_stats[node.depth].append({
                "depth": node.depth,
                "gamma": node.gamma,
                "prefix": prefix,
                "visits": node.visits,
                "mean_reward": node.mean_reward,
            })
            for gamma, child in sorted(node.children.items(), reverse=True):
                pending.append((child, prefix + [gamma]))
        for rows in depth_stats:
            rows.sort(key=lambda item: (item["prefix"], item["gamma"] is None))
        depth_summary = [
            {
                "depth": depth,
                "node_count": len(rows),
                "total_visits": sum(row["visits"] for row in rows),
            }
            for depth, rows in enumerate(depth_stats)
        ]
        return {
            "best_gamma_schedule": best_schedule,
            "best_exploitability": best_exploitability,
            "reference_exploitability": self.reference_exploitability,
            "gamma_candidates": list(self.gamma_candidates),
            "gamma_phase_policy": self.gamma_phase_policy,
            "gamma_phase_candidates": {
                phase: list(values)
                for phase, values in self.gamma_phase_candidates.items()
            },
            "phase_summary": self.phase_summary,
            "simulations_requested": self.simulations,
            "simulations_completed": simulation_limit,
            "initial_schedules_evaluated": len(self.initial_schedules),
            "simulation_budget": self.simulation_budget,
            "simulated_iterations": simulation_limit * self.iterations,
            "tree_depth": self.tree_depth,
            "max_expanded_depth": max_expanded_depth,
            "max_reached_depth": max_reached_depth,
            "nodes_created": nodes_created,
            "depth_stats": depth_stats,
            "depth_summary": depth_summary,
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
