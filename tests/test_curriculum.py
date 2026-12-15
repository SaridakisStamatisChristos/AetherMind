import unittest
from aethermind.advanced import TASKS, advanced_episodes
from aethermind.curriculum import CurriculumConfig, curriculum_episodes, experiment, search, scheduled_level
from aethermind.modular_research import search as original_search


class CurriculumTests(unittest.TestCase):
    def test_environment_contract(self):
        for seed in range(20):
            self.assertEqual(curriculum_episodes(seed, 2, 8, 2), advanced_episodes(seed, 2, 8))
            for level in range(3):
                suite = curriculum_episodes(seed, 2, 8, level)
                self.assertEqual(suite, curriculum_episodes(seed, 2, 8, level))
                self.assertEqual(len(suite), 8)
                for ep in suite:
                    self.assertEqual(len(ep.inputs), 8)
                    self.assertTrue(any(y is not None for y in ep.targets))
                    self.assertTrue(all(y in (None, -1, 1) for y in ep.targets))
                    self.assertTrue(all(-1 <= v <= 1 for x in ep.inputs for v in x))

    def test_easy_distractors_removed(self):
        for ep in curriculum_episodes(5, 6, 24, 0):
            if ep.task == "cue_recall":
                self.assertTrue(all(a == 0 for a, b in ep.inputs[1:] if b != 1))
            if ep.task == "interval":
                self.assertTrue(all(b == 0 for a, b in ep.inputs[1:]))

    def test_schedule(self):
        self.assertEqual([scheduled_level(g, 6) for g in range(6)], [0, 0, 1, 1, 2, 2])
        for n in range(3, 25):
            stages = [scheduled_level(g, n) for g in range(n)]
            self.assertEqual(set(stages), {0, 1, 2})
            self.assertGreaterEqual(stages.count(2), n // 3)

    def test_static_exact_baseline(self):
        cfg = CurriculumConfig((400, 401), 4, 3, 1, 8)
        original = original_search(cfg, 400, "modular")
        static = search(cfg, 400, "static")
        for key in ("champion_id", "champion", "train", "holdout", "candidate_evaluations",
                    "training_node_steps"):
            self.assertEqual(original[key], static[key])
        self.assertEqual(original["lineage"], [{k:v for k,v in r.items() if k != "level"}
                                               for r in static["lineage"]])

    def test_budget_and_stage_isolation(self):
        cfg = CurriculumConfig((400, 401), 4, 6, 1, 8)
        result = experiment(cfg)
        self.assertEqual(result, experiment(cfg))
        for row in result["rows"]:
            for name, run in row["methods"].items():
                self.assertEqual(run["candidate_evaluations"], 24)
                levels = [x["level"] for x in run["history"]]
                self.assertEqual(levels, sorted(levels))
                self.assertEqual(levels[-1], 2)
                hard = [x for x in run["lineage"] if x["level"] == 2]
                self.assertEqual(run["train"]["mean"], max(x["metrics"]["mean"] for x in hard))
                for h in run["history"]:
                    prefix = [x["metrics"]["mean"] for x in run["lineage"]
                              if x["generation"] <= h["generation"] and x["level"] == h["level"]]
                    self.assertEqual(h["stage_best"], max(prefix))
                if name != "static":
                    self.assertEqual(levels[0], 0)
                    self.assertGreaterEqual(levels.count(2), 2)
