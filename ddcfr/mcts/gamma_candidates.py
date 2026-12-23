"""Generate and load an unrestricted gamma candidate set for schedule MCTS."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path


GENERATION_METHODS = (
    "linear",
    "logarithmic",
    "quadratic_low",
    "quadratic_high",
    "stratified_random",
    "uniform_random",
)


def generate_gamma_candidate_config(
    lower,
    upper,
    count,
    method="linear",
    seed=0,
):
    """Return a reproducible config and its sorted candidate values.

    Every generated value is available at every schedule depth. Random methods
    use only the generation seed; the MCTS seed remains an independent setting.
    """
    if not math.isfinite(lower) or not math.isfinite(upper) or lower > upper:
        raise ValueError("gamma bounds must be finite and ordered")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("candidate count must be a positive integer")
    if method not in GENERATION_METHODS:
        raise ValueError(f"unknown gamma generation method: {method}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("candidate generation seed must be an integer")
    if count == 1:
        values = [(lower + upper) / 2.0]
    elif lower == upper:
        values = [float(lower)]
    elif method == "linear":
        values = [lower + (upper - lower) * i / (count - 1) for i in range(count)]
    elif method == "logarithmic":
        if lower <= 0:
            raise ValueError("logarithmic spacing requires a positive lower bound")
        log_low, log_high = math.log(lower), math.log(upper)
        values = [
            math.exp(log_low + (log_high - log_low) * i / (count - 1))
            for i in range(count)
        ]
    elif method == "quadratic_low":
        values = [lower + (upper - lower) * (i / (count - 1)) ** 2 for i in range(count)]
    elif method == "quadratic_high":
        values = [
            upper - (upper - lower) * (1.0 - i / (count - 1)) ** 2
            for i in range(count)
        ]
    elif method == "stratified_random":
        rng = random.Random(seed)
        values = [
            lower + (i + rng.random()) * (upper - lower) / count
            for i in range(count)
        ]
    else:  # uniform_random
        rng = random.Random(seed)
        values = [rng.uniform(lower, upper) for _ in range(count)]

    values = sorted(set(round(float(value), 12) for value in values))
    if not values:
        raise ValueError("gamma candidate generation produced an empty set")
    return {
        "schema_version": 1,
        "generation": {
            "lower": float(lower),
            "upper": float(upper),
            "count_requested": int(count),
            "count_generated": len(values),
            "method": method,
            "seed": int(seed),
        },
        "gamma_candidates": values,
    }


def load_gamma_candidate_config(path):
    """Read a generation config, validating that saved values match metadata."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("gamma candidate config must be a JSON object")
    values = data.get("gamma_candidates")
    generation = data.get("generation")
    if not isinstance(values, list) or not values:
        raise ValueError("gamma candidate config must contain gamma_candidates")
    values = [float(value) for value in values]
    if not all(math.isfinite(value) for value in values):
        raise ValueError("gamma candidates must be finite")
    if len(set(values)) != len(values):
        raise ValueError("gamma candidates must be unique")
    values = sorted(values)
    if generation is not None:
        expected = generate_gamma_candidate_config(
            float(generation["lower"]),
            float(generation["upper"]),
            int(generation["count_requested"]),
            str(generation["method"]),
            int(generation.get("seed", 0)),
        )["gamma_candidates"]
        if expected != values:
            raise ValueError("saved gamma candidates do not match generation metadata")
    normalized = dict(data)
    normalized["generation"] = generation
    normalized["gamma_candidates"] = values
    return normalized
