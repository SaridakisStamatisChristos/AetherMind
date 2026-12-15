import unittest
from pathlib import Path
import tempfile
from aethermind.benchmark import BenchmarkConfig, METHODS, benchmark, paired_summary
from aethermind.cli import verify
from aethermind.evolution import run
from aethermind.genome import OPS
from aethermind.persistence import publish, runtime_identity


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.config = BenchmarkConfig((100, 101), 4, 3, 1, 8)

    def test_equal_budget_and_common_initialization(self):
        result = benchmark(self.config)
        self.assertEqual(result, benchmark(self.config))
        for row in result["rows"]:
            self.assertEqual(set(row["methods"]), set(METHODS))
            self.assertEqual(row["zero_reference"]["mean"], .75)
            for m in METHODS:
                record = row["methods"][m]
                self.assertEqual(record["candidate_evaluations"], 12)
                self.assertEqual(len(record["trace"]), 12)
                self.assertEqual(record["training_node_steps"],
                                 32 * sum(r["nodes"] for r in record["trace"]))
                self.assertIn(record["champion_id"], {r["id"] for r in record["trace"]})
            for m in ("uniform", "fixed_topology", "random"):
                self.assertEqual(row["methods"][m]["initial_ids"],
                                 row["methods"]["adaptive"]["initial_ids"])
        for c in result["summary"]["adaptive_minus_baselines"].values():
            self.assertEqual(c["wins"] + c["ties"] + c["losses"], 2)

    def test_restrictions_and_checkpoint(self):
        c = self.config.experiment(100, "fixed_topology")
        r = run(c)
        self.assertEqual({row["strategy"] for row in r["lineage"]},
                         {"genesis", "elite", "parametric"})
        self.assertTrue(all(row["metrics"]["nodes"] == 4 for row in r["lineage"]))
        topology = lambda g: (tuple(tuple(n[:3]) for n in g["nodes"]), tuple(g["outputs"]))
        initial = {topology(row["genome"]) for row in r["lineage"][:c.population]}
        self.assertTrue(all(topology(row["genome"]) in initial for row in r["lineage"]))
        s = []
        run(c, checkpoint=s.append, stop_after=1)
        self.assertEqual(run(c, snapshot=s[-1]), r)
        c = self.config.experiment(100, "classic_ops")
        self.assertTrue(all(n[0] in OPS for row in run(c)["lineage"]
                            for n in row["genome"]["nodes"]))

    def test_signed_comparison(self):
        result = benchmark(self.config)
        rows = result["rows"]
        for row in rows:
            row["methods"]["adaptive"]["holdout"]["mean"] = .1
            row["methods"]["random"]["holdout"]["mean"] = .9
        c = paired_summary(rows)["adaptive_minus_baselines"]["random"]
        self.assertEqual(c["losses"], 2)
        self.assertAlmostEqual(c["mean_delta"], -.8)

    def test_bundle_replay_and_resealed_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "benchmark.json"
            result = benchmark(self.config)
            publish(p, "benchmark", {"runtime": runtime_identity(), "result": result})
            self.assertEqual(verify(p, True)["replay"], "verified")
            result["summary"]["seed_count"] = 10
            publish(p, "benchmark", {"runtime": runtime_identity(), "result": result})
            with self.assertRaisesRegex(ValueError, "benchmark replay mismatch"):
                verify(p, True)

    def test_invalid_budget(self):
        for seeds in ((1,), (1, 1), (True, 2)):
            with self.assertRaises(ValueError):
                BenchmarkConfig(seeds)
        with self.assertRaises(ValueError):
            BenchmarkConfig((1, 2), 512, 1000)
