import unittest
from pathlib import Path
from random import Random
import tempfile
from aethermind.advanced import TASKS
from aethermind.exploration import ExplorationConfig, METHODS, experiment, lexicase, local_edit, runtime, verify
from aethermind.modular import create, ModularGenome
from aethermind.modular_research import search as original_search
from aethermind.persistence import publish


class ExplorationTests(unittest.TestCase):
    def test_lexicase_preserves_specialists(self):
        rows = [("specialist-a", {"tasks": dict(zip(TASKS, (1., 0., 0., 0.)))}, "a"),
                ("specialist-b", {"tasks": dict(zip(TASKS, (0., 1., 0., 0.)))}, "b"),
                ("dominated", {"tasks": dict(zip(TASKS, (0., 0., 0., 0.)))}, "c")]
        chosen = {lexicase(rows, Random(s))[0] for s in range(100)}
        self.assertEqual(chosen, {"specialist-a", "specialist-b"})
        with self.assertRaises(ValueError):
            lexicase([], Random(0))

    def test_local_edit_one_field(self):
        rng = Random(21)
        g = create(rng)
        for _ in range(100):
            h = local_edit(g, rng)
            self.assertEqual(h.routes, g.routes)
            self.assertEqual(h.writes, g.writes)
            self.assertEqual(h.outputs, g.outputs)
            self.assertEqual(h.cycles, g.cycles)
            changes = 0
            for a, b in zip(g.modules, h.modules, strict=True):
                self.assertEqual(a.outputs, b.outputs)
                self.assertEqual(len(a.nodes), len(b.nodes))
                for x, y in zip(a.record()["nodes"], b.record()["nodes"], strict=True):
                    changes += sum(u != v for u, v in zip(x, y, strict=True))
            self.assertLessEqual(changes, 1)
            self.assertEqual(h, ModularGenome.from_record(h.record()))
            g = h

    def test_budget_lineage_and_baseline(self):
        cfg = ExplorationConfig((500, 501), 4, 4, 1, 8)
        result = experiment(cfg)
        self.assertEqual(result, experiment(cfg))
        self.assertEqual(result["rows"][0]["methods"]["baseline"], original_search(cfg, 500, "modular"))
        for row in result["rows"]:
            for name in METHODS:
                run = row["methods"][name]
                self.assertEqual(run["candidate_evaluations"], 16)
                self.assertEqual(run["train"]["mean"], max(r["metrics"]["mean"] for r in run["lineage"]))
                seen = set()
                for generation in range(4):
                    group = [r for r in run["lineage"] if r["generation"] == generation]
                    self.assertTrue(all(set(r["parents"]) <= seen for r in group))
                    if name != "baseline":
                        for r in group:
                            if r["operator"] in ("immigrant", "genesis"):
                                self.assertEqual(r["parents"], [])
                    seen.update(r["id"] for r in group)

    def test_replay_and_resealed_failure(self):
        cfg = ExplorationConfig((500, 501), 4, 2, 1, 8)
        result = experiment(cfg)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "exploration.json"
            payload = {"runtime": runtime(), "experiment": "exploration-v1", "result": result}
            publish(p, "discovery", payload)
            self.assertEqual(verify(p)["replay"], "verified")
            result["summary"]["combined"]["mean"] = -1
            publish(p, "discovery", payload)
            with self.assertRaisesRegex(ValueError, "replay mismatch"):
                verify(p)
