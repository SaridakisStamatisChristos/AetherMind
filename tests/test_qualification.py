import unittest
from aethermind.benchmark import BenchmarkConfig, benchmark
from aethermind.evolution import Config, rank, run


class QualificationTests(unittest.TestCase):
    def test_confidence_reward_counterexample(self):
        weak = {"mean": .75, "calibration": 1., "nodes": 4}
        better = {"mean": .79, "calibration": .5, "nodes": 4}
        self.assertGreater(rank(weak), rank(better))
        self.assertGreater(rank(better, "performance"), rank(weak, "performance"))
        with self.assertRaises(ValueError):
            rank(weak, "unknown")

    def test_performance_selection_and_recovery(self):
        cfg = Config(seed=200, population=8, generations=4, episode_count=2, length=12,
                     profile="advanced", objective="performance")
        result = run(cfg)
        expected = max(result["lineage"], key=lambda r: (r["metrics"]["mean"], r["id"]))
        self.assertEqual(result["champion_id"], expected["id"])
        self.assertEqual(result["train"]["mean"], expected["metrics"]["mean"])
        states = []
        run(cfg, checkpoint=states.append, stop_after=2)
        self.assertEqual(run(cfg, snapshot=states[-1]), result)

    def test_performance_budget_all_methods(self):
        cfg = BenchmarkConfig((200, 201), 4, 3, 1, 8, "performance")
        r = benchmark(cfg)
        self.assertEqual(r["config"]["objective"], "performance")
        for row in r["rows"]:
            for method in row["methods"].values():
                self.assertEqual(method["candidate_evaluations"], 12)
                self.assertEqual(max(t["rank"] for t in method["trace"]),
                                 method["train"]["mean"])

    def test_config_types_and_seeds(self):
        for kwargs in ({"seed": -1}, {"seed": True}, {"population": 4.5},
                       {"episode_count": True}, {"objective": "invalid"}):
            with self.assertRaises(ValueError):
                Config(**kwargs)
        with self.assertRaises(ValueError):
            BenchmarkConfig((-1, 1))
