import unittest
from pathlib import Path
from random import Random
import tempfile
from aethermind.advanced import advanced_episodes
from aethermind.compute_research import ComputeConfig, METHODS, experiment, measure, resource_cost, runtime, verify
from aethermind.genome import Genome, genesis
from aethermind.modular import ModularGenome, create
from aethermind.persistence import publish


class ComputeResearchTests(unittest.TestCase):
    def test_cost_matches_runtime(self):
        suite = advanced_episodes(1600, 1, 8)
        rng = Random(23)
        for modular in (False, True):
            for _ in range(10):
                g = create(rng) if modular else genesis(rng)
                m = measure(g, suite, modular)
                self.assertEqual(resource_cost(g, modular, 32),
                                 (m["node_steps"], m["memory_slot_updates"]))

    def test_budget_and_ancestry(self):
        cfg = ComputeConfig((800, 801), 4, 1, 8, 104)
        result = experiment(cfg)
        self.assertEqual(result, experiment(cfg))
        for row in result["rows"]:
            for name in METHODS:
                r = row["methods"][name]
                self.assertLessEqual(r["spent"], cfg.compute_cap)
                self.assertLess(r["unused"], r["first_unaffordable"]["cost"])
                self.assertGreaterEqual(r["candidate_evaluations"], 4)
                cost, seen = 0, set()
                cls = ModularGenome if name.startswith("modular") else Genome
                for item in r["lineage"]:
                    g = cls.from_record(item["genome"])
                    self.assertEqual(g.identity, item["id"])
                    self.assertTrue(set(item["parents"]) <= seen)
                    seen.add(item["id"])
                    expected = sum(resource_cost(g, name.startswith("modular"), cfg.sensory_steps))
                    self.assertEqual(expected, item["cost"])
                    cost += expected
                    self.assertEqual(cost, item["cumulative_cost"])
                self.assertEqual(cost, r["spent"])
                self.assertEqual(r["train"]["mean"], max(x["metrics"]["mean"] for x in r["lineage"]))
                self.assertEqual(r["spent"] + r["unused"], cfg.compute_cap)

    def test_invalid_budget(self):
        for budget in (True, 103, 20001):
            with self.assertRaises(ValueError):
                ComputeConfig((800, 801), 4, 1, 8, budget)

    def test_bundle_replay_and_resealed_failure(self):
        cfg = ComputeConfig((800, 801), 4, 1, 8, 104)
        result = experiment(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "compute.json"
            payload = {"runtime": runtime(), "experiment": "compute-v1", "result": result}
            publish(p, "discovery", payload)
            self.assertEqual(verify(p)["replay"], "verified")
            result["summary"]["modular_combined"]["mean"] = -1
            publish(p, "discovery", payload)
            with self.assertRaisesRegex(ValueError, "replay mismatch"):
                verify(p)
