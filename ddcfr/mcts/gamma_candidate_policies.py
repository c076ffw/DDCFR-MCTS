"""Depth-aware candidate generation policies for gamma-schedule MCTS."""

from __future__ import annotations

import math


POLICY_NAMES = (
    "all",
    "pair_high_mid_low",
    "pair_high_mid_low_early",
    "pair_high_mid_low_late",
    "pair_low_mid_high",
    "linear_2",
    "linear_3",
    "linear_4",
    "linear_6",
    "dynamic_2_4_2",
    "dynamic_4_2_2",
    "dynamic_2_3_4",
    "dynamic_6_3_2",
    "dynamic_2_6_2",
    "monotone_down_2",
    "monotone_down_3",
    "local_smooth_3",
    "local_smooth_5",
    "schedule_neighborhood_1",
    "schedule_neighborhood_2",
    "schedule_band_2",
    "schedule_band_3",
    "schedule_band_4",
)


def _nearest(candidates, center, count):
    count = min(count, len(candidates))
    chosen = sorted(candidates, key=lambda value: (abs(value - center), -value))[:count]
    return sorted(chosen)


def _linear_center(depth, tree_depth, low, high, reverse=False):
    fraction = depth / max(1, tree_depth - 1)
    if reverse:
        return low + fraction * (high - low)
    return high - fraction * (high - low)


def create_gamma_candidate_policy(name, *, center_schedule=None):
    """Create a policy mapping depth and previous gamma to allowed candidates.

    Candidate policies only alter which gamma values can be expanded or sampled
    at each schedule depth. MCTS selection, rollout evaluation, and backpropagation
    remain unchanged.
    """
    if name not in POLICY_NAMES:
        raise ValueError(f"unknown gamma candidate policy: {name}")
    if name.startswith(("schedule_neighborhood_", "schedule_band_")):
        if center_schedule is None:
            raise ValueError(f"{name} requires a center gamma schedule")
        center_schedule = tuple(float(value) for value in center_schedule)
        if not center_schedule or not all(math.isfinite(value) for value in center_schedule):
            raise ValueError("center gamma schedule must contain finite values")

    def policy(depth, previous_gamma, gamma_candidates, tree_depth):
        candidates = tuple(sorted(float(value) for value in gamma_candidates))
        low, high = candidates[0], candidates[-1]

        if name == "all":
            return candidates

        if name.startswith("schedule_neighborhood_"):
            if depth >= len(center_schedule):
                raise ValueError("center gamma schedule is shorter than the MCTS tree")
            radius = int(name.rsplit("_", 1)[1])
            center = center_schedule[depth]
            available = [value for value in candidates if abs(value - center) <= radius + 1e-12]
            return available or _nearest(candidates, center, min(2 * radius + 1, len(candidates)))

        if name.startswith("schedule_band_"):
            if depth >= len(center_schedule):
                raise ValueError("center gamma schedule is shorter than the MCTS tree")
            count = int(name.rsplit("_", 1)[1])
            return _nearest(candidates, center_schedule[depth], count)

        if name.startswith("linear_"):
            count = int(name.rsplit("_", 1)[1])
            center = _linear_center(depth, tree_depth, low, high)
            return _nearest(candidates, center, count)

        if name.startswith("dynamic_"):
            counts = tuple(int(value) for value in name.removeprefix("dynamic_").split("_"))
            fraction = depth / max(1, tree_depth - 1)
            band = min(2, int(fraction * 3))
            return _nearest(
                candidates,
                _linear_center(depth, tree_depth, low, high),
                counts[band],
            )

        if name.startswith("pair_high_mid_low") or name == "pair_low_mid_high":
            fraction = depth / max(1, tree_depth - 1)
            if name == "pair_low_mid_high":
                centers = (low + 0.5, (low + high) / 2, high - 0.5)
                first_cut, second_cut = 1 / 3, 2 / 3
            elif name == "pair_high_mid_low_early":
                centers = (high - 0.5, (low + high) / 2, low + 0.5)
                first_cut, second_cut = 0.2, 0.7
            elif name == "pair_high_mid_low_late":
                centers = (high - 0.5, (low + high) / 2, low + 0.5)
                first_cut, second_cut = 0.4, 0.6
            else:
                centers = (high - 0.5, (low + high) / 2, low + 0.5)
                first_cut, second_cut = 1 / 3, 2 / 3
            phase = 0 if fraction < first_cut else (1 if fraction < second_cut else 2)
            return _nearest(candidates, centers[phase], 2)

        if name.startswith("monotone_down_"):
            count = int(name.rsplit("_", 1)[1])
            if previous_gamma is None:
                return _nearest(candidates, high, count)
            allowed = [value for value in candidates if value <= previous_gamma + 1e-12]
            if not allowed:
                allowed = [min(candidates, key=lambda value: abs(value - previous_gamma))]
            return _nearest(allowed, previous_gamma, count)

        if name.startswith("local_smooth_"):
            count = int(name.rsplit("_", 1)[1])
            if previous_gamma is None:
                center = high
            else:
                center = previous_gamma
            return _nearest(candidates, center, count)

        raise ValueError(f"unimplemented gamma candidate policy: {name}")

    policy.policy_name = name
    policy.center_schedule = center_schedule
    return policy
