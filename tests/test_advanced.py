import unittest
from random import Random
from aethermind.advanced import TASKS, advanced_episodes, advanced_evaluate, interventions
from aethermind.evolution import Config, run
from aethermind.genome import ADVANCED_OPS, OPS, Gene, Genome, Mind, genesis, mutate


class AdvancedTests(unittest.TestCase):
    def test_new_ops_and_legacy_sampling(self):
        for op in ADVANCED_OPS:
            mind = Mind(Genome((Gene(op, 0, 1, 1, 1, 0),), (2, 2)))
            for _ in range(20):
                self.assertTrue(all(-1 <= v <= 1 for v in mind.step((1, -1))))
        rng = Random(6)
        g = genesis(rng)
        for _ in range(100):
            g = mutate(g, rng)
            self.assertTrue(all(n.op in OPS for n in g.nodes))

    def test_attention_accumulation_and_feedback(self):
        a = Mind(Genome((Gene("attention", 0, 1, 1, 1, 0),), (2, 2)))
        self.assertAlmostEqual(a.step((1, -1))[0], 0.)
        a.step((1, 1))
        self.assertGreater(a.step((1, -1))[0], 0.)
        m = Mind(Genome((Gene("accumulate", 0, 1, 1, 0, 0),), (2, 2)))
        first = m.step((1, 0))[0]
        self.assertGreater(m.step((1, 0))[0], first)
        s = Mind(Genome((Gene("sum", 0, 1, 1, 0, 0),
                         Gene("selfread", 0, 1, 1, 0, 0)), (2, 3)))
        self.assertEqual(s.step((1, 0))[1], 0.)
        self.assertGreater(s.step((-1, 0))[1], 0.)

    def test_episode_contract(self):
        for seed in range(20):
            suite = advanced_episodes(seed, 3, 4)
            self.assertEqual(len(suite), 12)
            self.assertEqual({e.task for e in suite}, set(TASKS))
            for e in suite:
                self.assertEqual(len(e.inputs), len(e.targets))
                self.assertIsNone(e.targets[0])
                self.assertTrue(any(y is not None for y in e.targets))
                self.assertTrue(all(y in (None, -1, 1) for y in e.targets))
            self.assertEqual(suite, advanced_episodes(seed, 3, 4))

    def test_cue_query_is_not_target_leak(self):
        suite = advanced_episodes(4, 20, 24)
        for ep in suite:
            if ep.task != "cue_recall":
                continue
            stored = None
            for (a, b), target in zip(ep.inputs[1:], ep.targets[1:]):
                if b == 1:
                    stored = a
                    self.assertIsNone(target)
                if b == -1:
                    self.assertEqual(target, stored)

    def test_interventions_memoryless_negative_control(self):
        g = Genome((Gene("sum", 0, 1, .5, .5, 0),), (2, 2))
        d = interventions(g, advanced_episodes(4))
        self.assertEqual(d["memory_delta"], 0.)
        self.assertEqual(d["output_feedback_delta"], 0.)
        self.assertEqual(d["lesions"][0]["delta"], 0.)

    def test_interventions_recurrent_positive_control(self):
        g = Genome((Gene("accumulate", 0, 1, 1, 0, 0),), (2, 2))
        d = interventions(g, advanced_episodes(7))
        self.assertNotEqual(d["memory_delta"], 0.)
        self.assertEqual(d["reset"], d["output_clamp"])
        self.assertEqual(d["lesions"][0]["delta"], d["memory_delta"])

    def test_advanced_replay_and_resume(self):
        c = Config(seed=9, population=8, generations=4, episode_count=2, length=12,
                   profile="advanced")
        expected = run(c)
        states = []
        self.assertIsNone(run(c, checkpoint=states.append, stop_after=2))
        self.assertEqual(run(c, snapshot=states[-1]), expected)
        self.assertEqual(expected, run(c))
        g = Genome.from_record(expected["champion"])
        holdout = advanced_episodes(19, 4, 12)
        self.assertEqual(expected["holdout"], advanced_evaluate(g, holdout))
        self.assertEqual(expected["interventions"]["intact"], expected["holdout"])
        self.assertTrue(any(n[0] in set(ADVANCED_OPS) - set(OPS) for row in expected["lineage"]
                            for n in row["genome"]["nodes"]))
        self.assertNotIn("interventions", run(Config(population=4, generations=1,
                                                     episode_count=1, length=4)))


if __name__ == "__main__":
    unittest.main()
