import unittest
from aethermind.advanced import advanced_episodes
from aethermind.diagnostics import positive_control, reference_predictions


class DiagnosticTests(unittest.TestCase):
    def test_solvable_deterministic_probes(self):
        for seed in range(20):
            result = positive_control(advanced_episodes(seed, 3, 12))
            for task in ("cue_recall", "context_switch", "interval"):
                self.assertEqual(result["tasks"][task], 1.)
            self.assertTrue(0 <= result["tasks"]["hidden_signal"] <= 1)

    def test_bayesian_update(self):
        p = reference_predictions(((0, .75), (1, 0), (1, 0)))
        self.assertAlmostEqual(p[1], .5)
        prior = .85 * .75 + .075
        posterior = .75 * prior / (.75 * prior + .25 * (1 - prior))
        self.assertAlmostEqual(p[2], 2 * posterior - 1)

    def test_hidden_signal_positive_control(self):
        scores = [positive_control(advanced_episodes(seed, 8, 24))["tasks"]["hidden_signal"]
                  for seed in range(600, 612)]
        self.assertGreater(sum(scores) / len(scores), .75)

    def test_invalid_cue(self):
        with self.assertRaises(ValueError):
            reference_predictions(((1, 0),))
