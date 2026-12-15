import math
from random import Random
import unittest
from aethermind.genome import Gene, Genome, Mind, genesis, mutate, recombine
from aethermind.evolution import Config, run, rank
from aethermind.tasks import episodes, evaluate


class GraphTests(unittest.TestCase):
    def test_synchronous_delay(self):
        m = Mind(Genome((Gene("sum", 0, 1, 1, 0, 0),
                         Gene("sum", 2, 1, 1, 0, 0)), (3, 2)))
        self.assertEqual(m.step((1, 0)), (0, 1))
        self.assertEqual(m.step((-1, 0)), (1, -1))
        m.reset()
        self.assertEqual(m.step((-1, 0)), (0, -1))

    def test_validation(self):
        for bad in (float("nan"), float("inf"), 5):
            with self.assertRaises(ValueError):
                Gene("sum", 0, 0, bad, 0, 0)
        with self.assertRaises(ValueError):
            Genome((Gene("sum", 9, 0, 1, 0, 0),), (2, 2))
        with self.assertRaises(ValueError):
            Mind(genesis(Random(1))).step((float("nan"), 0))

    def test_mutation_and_fusion_stress(self):
        rng = Random(87)
        a = genesis(rng)
        for i in range(400):
            a = mutate(a, rng, ("mixed", "structural", "parametric")[i % 3])
            if i % 5 == 0:
                a = recombine(a, genesis(rng, rng.randrange(1, 33)), rng)
            self.assertEqual(a, Genome.from_record(a.record()))
            self.assertEqual(a.identity, Genome.from_record(a.record()).identity)
            m = Mind(a)
            for _ in range(5):
                self.assertTrue(all(math.isfinite(v) and abs(v) <= 1
                                    for v in m.step((1, -1)) + m.state))

    def test_delay_probe(self):
        g = Genome((Gene("sum", 0, 1, 1, 0, 0),
                    Gene("sum", 2, 1, 1, 0, 0)), (3, 2))
        self.assertEqual(evaluate(g, episodes(1))["tasks"]["delay"], 1.0)


class ResearchTests(unittest.TestCase):
    def test_replay_and_elitism(self):
        c = Config(seed=19, population=8, generations=4, episode_count=2, length=8)
        a = run(c)
        self.assertEqual(a, run(c))
        best = [h["best_ever"] for h in a["history"]]
        self.assertEqual(best, sorted(best))
        self.assertGreaterEqual(rank(a["train"]), a["initial_best"])
        self.assertEqual(len(a["lineage"]), c.population * c.generations)
        self.assertEqual(Genome.from_record(a["champion"]).identity, a["champion_id"])
        seen = set()
        for generation in range(c.generations):
            rows = [x for x in a["lineage"] if x["generation"] == generation]
            for row in rows:
                self.assertTrue(set(row["parents"]) <= seen)
            seen.update(row["id"] for row in rows)
        self.assertTrue(all(x["id"] in seen for x in a["archive"]))

    def test_holdout_replay(self):
        c = Config(seed=7, population=4, generations=2, episode_count=1, length=6)
        result = run(c, adaptive=False)
        g = Genome.from_record(result["champion"])
        self.assertEqual(result["holdout"], evaluate(g, episodes(15, 2, 6)))
        self.assertFalse(result["adaptive"])

    def test_config(self):
        for kwargs in ({"population": 3}, {"generations": 0}, {"length": 3}):
            with self.assertRaises(ValueError):
                Config(**kwargs)


if __name__ == "__main__":
    unittest.main()
