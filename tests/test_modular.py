import unittest
from pathlib import Path
import tempfile
from random import Random
from aethermind.genome import Gene, Genome
from aethermind.modular import ModularGenome, ModularMind, create, vary
from aethermind.modular_research import ResearchConfig, experiment, METHODS, bundle, verify
from aethermind.persistence import publish


def copy_graph():
    return Genome((Gene("sum", 0, 1, 1, 0, 0), Gene("sum", 0, 1, 0, 1, 0)), (2, 3))


class ModularTests(unittest.TestCase):
    def test_synchronous_modules_and_cycles(self):
        g = ModularGenome((copy_graph(), copy_graph()), ((0, 1), (2, 3)),
                          ((0, 1), (2, 3)), (2, 3), 2)
        m = ModularMind(g, single_cycle=True)
        self.assertEqual(m.step((1, -1)), (0., 0.))
        self.assertEqual(m.step((-1, 1)), (1., -1.))
        m.reset()
        self.assertEqual(m.step((1, -1)), (0., 0.))
        self.assertEqual(ModularMind(g).step((1, -1)), (1., -1.))

    def test_memory_commit_and_ablation(self):
        g = ModularGenome((copy_graph(), copy_graph()), ((0, 1), (6, 7)),
                          ((0, 1), (0, 1)), (2, 3), 3)
        m = ModularMind(g)
        self.assertEqual(m.step((1, 1)), (0., 0.))
        self.assertEqual(m.memory, (1., 1.))
        self.assertEqual(m.step((-1, -1)), (1., 1.))
        self.assertEqual(m.memory, (1., 1.))
        m.reset()
        self.assertEqual(m.memory, (0., 0.))
        no_memory = ModularMind(g, memory=False)
        no_memory.step((1, 1))
        self.assertEqual(no_memory.step((-1, -1)), (0., 0.))

    def test_roundtrip_mutation_and_bounds(self):
        rng = Random(23)
        g = create(rng)
        for i in range(200):
            g = vary(g, rng, create(rng) if i % 7 == 0 else None)
            h = ModularGenome.from_record(g.record())
            self.assertEqual(h, g)
            self.assertEqual(h.identity, g.identity)
            m = ModularMind(g)
            for _ in range(4):
                self.assertTrue(all(-1 <= v <= 1 for v in m.step((1, -1)) + m.memory))
        with self.assertRaises(ValueError):
            ModularGenome(g.modules, ((8, 0), (0, 1)), g.writes, g.outputs, 1)
        with self.assertRaises(ValueError):
            ModularGenome(g.modules, g.routes, g.writes, g.outputs, 4)

    def test_experiment_budget_and_replay(self):
        cfg = ResearchConfig((300, 301), 4, 3, 1, 8)
        result = experiment(cfg)
        self.assertEqual(result, experiment(cfg))
        for row in result["rows"]:
            for name in METHODS:
                r = row["methods"][name]
                self.assertEqual(r["candidate_evaluations"], 12)
                if name == "no_memory":
                    self.assertEqual(r["training_memory_slot_updates"], 0)
                if name == "one_cycle":
                    expected = sum(sum(len(g["nodes"]) for g in item["genome"]["modules"])
                                   for item in r["lineage"]) * 32
                    self.assertEqual(r["training_node_steps"], expected)
                if name != "flat":
                    seen = set()
                    for gen in range(3):
                        cohort = [x for x in r["lineage"] if x["generation"] == gen]
                        self.assertTrue(all(set(x["parents"]) <= seen for x in cohort))
                        seen.update(x["id"] for x in cohort)
                    self.assertIn(r["champion_id"], seen)
                    self.assertEqual(r["train"]["mean"],
                                     max(x["metrics"]["mean"] for x in r["lineage"]))

    def test_bundle_replay_and_resealed_failure(self):
        cfg = ResearchConfig((300, 301), 4, 2, 1, 8)
        result = experiment(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "modular.json"
            publish(path, "discovery", bundle(result))
            self.assertEqual(verify(path, replay=True)["replay"], "verified")
            result["summary"]["modular"]["mean"] = -1
            publish(path, "discovery", bundle(result))
            with self.assertRaisesRegex(ValueError, "replay mismatch"):
                verify(path, replay=True)
