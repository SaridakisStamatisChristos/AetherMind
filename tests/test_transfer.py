import unittest
from pathlib import Path
import tempfile
from aethermind.advanced import TASKS, advanced_episodes
from aethermind.genome import Gene, Genome
from aethermind.transfer import TransferConfig, WORLDS, OOD, experiment, worlds, switch_measure, runtime, verify
from aethermind.persistence import publish


class TransferTests(unittest.TestCase):
    def test_world_contracts(self):
        cfg = TransferConfig((900, 901), 4, 1, 8, 104)
        suites = worlds(cfg, 900)
        self.assertEqual(suites, worlds(cfg, 900))
        self.assertEqual(suites["in_distribution"], advanced_episodes(1801, 2, 8))
        for w in ("long_horizon", "combined_shift"):
            self.assertTrue(all(len(ep.inputs) == 16 for ep in suites[w]))
        for a, b in zip(suites["in_distribution"], suites["sensor_shift"], strict=True):
            self.assertEqual(a.targets, b.targets)
            self.assertEqual(b.inputs, tuple((x*.5, y*.5) for x, y in a.inputs))
        self.assertEqual(suites["switch_reset"], suites["switch_continuous"])
        for group in suites["switch_continuous"]:
            self.assertEqual({ep.task for ep in group}, set(TASKS))
        for w in ("dynamics_shift", "combined_shift"):
            for ep in suites[w]:
                self.assertTrue(any(y is not None for y in ep.targets))
                self.assertTrue(all(y in (None, -1, 1) for y in ep.targets))
                self.assertTrue(all(-1 <= v <= 1 for x in ep.inputs for v in x))

    def test_zero_reference_switch(self):
        cfg = TransferConfig((900, 901), 4, 1, 8, 104)
        g = Genome((Gene("sum", 0, 0, 0, 0, 0),), (2, 2))
        groups = worlds(cfg, 900)["switch_reset"]
        a = switch_measure(g, groups, False, reset_between=True)
        b = switch_measure(g, groups, False, reset_between=False)
        self.assertEqual(a, b)
        self.assertEqual(a["mean"], .75)

    def test_frozen_selection_and_replay(self):
        cfg = TransferConfig((900, 901), 4, 1, 8, 104)
        result = experiment(cfg)
        self.assertEqual(result, experiment(cfg))
        for row in result["rows"]:
            for record in row["methods"].values():
                r, t = record["training"], record["transfer"]
                self.assertEqual(r["champion_id"], t["champion_id"])
                self.assertLessEqual(r["spent"], cfg.compute_cap)
                self.assertEqual(set(t["worlds"]), set(WORLDS))
                self.assertEqual(t["worst_ood"], min(t["worlds"][w]["mean"] for w in OOD))
                self.assertAlmostEqual(t["worlds"]["switch_reset"]["mean"], t["worlds"]["in_distribution"]["mean"])
                self.assertAlmostEqual(t["switch_delta"], t["worlds"]["switch_continuous"]["mean"] -
                                       t["worlds"]["switch_reset"]["mean"])

    def test_bundle_replay_and_resealed_failure(self):
        cfg = TransferConfig((900, 901), 4, 1, 8, 104)
        result = experiment(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "transfer.json"
            payload = {"runtime": runtime(), "experiment": "transfer-v1", "result": result}
            publish(p, "discovery", payload)
            self.assertEqual(verify(p)["replay"], "verified")
            result["summary"]["modular_combined"]["ood_mean"] = -1
            publish(p, "discovery", payload)
            with self.assertRaisesRegex(ValueError, "replay mismatch"):
                verify(p)
