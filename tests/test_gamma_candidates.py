import json
from pathlib import Path
import tempfile
import unittest

from ddcfr.mcts.gamma_candidates import (
    generate_gamma_candidate_config,
    load_gamma_candidate_config,
)


class GammaCandidateGenerationTest(unittest.TestCase):
    def test_generation_methods_are_bounded_and_reproducible(self):
        for method in (
            "linear", "logarithmic", "quadratic_low", "quadratic_high",
            "stratified_random", "uniform_random",
        ):
            with self.subTest(method=method):
                lower = 1.0 if method == "logarithmic" else 0.0
                first = generate_gamma_candidate_config(lower, 10.0, 9, method, 13)
                second = generate_gamma_candidate_config(lower, 10.0, 9, method, 13)
                self.assertEqual(first, second)
                self.assertEqual(len(first["gamma_candidates"]), 9)
                self.assertTrue(all(
                    lower <= value <= 10.0
                    for value in first["gamma_candidates"]
                ))

    def test_linear_generation_includes_both_endpoints(self):
        config = generate_gamma_candidate_config(0.0, 10.0, 6, "linear")
        self.assertEqual(config["gamma_candidates"], [0.0, 2.0, 4.0, 6.0, 8.0, 10.0])

    def test_loaded_config_checks_generation_metadata(self):
        config = generate_gamma_candidate_config(0.0, 4.0, 5, "quadratic_low", 7)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "candidates.json"
            path.write_text(json.dumps(config), encoding="utf-8")
            self.assertEqual(
                load_gamma_candidate_config(path)["gamma_candidates"],
                config["gamma_candidates"],
            )
            config["gamma_candidates"][0] = 0.5
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_gamma_candidate_config(path)


if __name__ == "__main__":
    unittest.main()
