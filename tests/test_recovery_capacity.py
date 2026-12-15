import unittest
from pathlib import Path
import tempfile
from aethermind.advanced import advanced_episodes
from aethermind.capacity import score_task, experiment as capacity_experiment
from aethermind.modular_research import ResearchConfig, experiment, verify
from aethermind.persistence import publish, read_bundle, clone_json


class RecoveryCapacityTests(unittest.TestCase):
    def test_capacity_witnesses(self):
        for seed in range(10):
            suite = advanced_episodes(seed, 3, 12)
            for task in ("cue_recall", "context_switch"):
                self.assertEqual(score_task(task, suite), 1.)
                self.assertEqual(score_task(task, suite, memory=False), .75)
        self.assertGreater(capacity_experiment()["means"]["hidden_signal"], .75)

    def test_resume_every_method_boundary(self):
        cfg = ResearchConfig((300, 301), 4, 2, 1, 8)
        expected = experiment(cfg)
        states = []
        self.assertEqual(experiment(cfg, checkpoint=states.append), expected)
        self.assertEqual(len(states), 10)
        for snapshot in states:
            self.assertEqual(experiment(cfg, snapshot=snapshot), expected)
        self.assertEqual(len(states[0]["completed"]), 1)

    def test_disk_resume_replay_and_resealed_failure(self):
        cfg = ResearchConfig((300, 301), 4, 2, 1, 8)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            self.assertIsNone(experiment(cfg, checkpoint=lambda s: publish(path, "checkpoint", s),
                                         stop_after=3))
            self.assertEqual(verify(path, replay=True)["replay"], "verified")
            _, state = read_bundle(path, "checkpoint")
            self.assertEqual(experiment(cfg, snapshot=state), experiment(cfg))
            invalid = clone_json(state)
            invalid["completed"][0]["method"] = "flat"
            with self.assertRaisesRegex(ValueError, "order"):
                experiment(cfg, snapshot=invalid)
            state["completed"][0]["result"]["holdout"]["mean"] = -1
            publish(path, "checkpoint", state)
            with self.assertRaisesRegex(ValueError, "replay mismatch"):
                verify(path, replay=True)

    def test_reject_incompatible_checkpoint(self):
        cfg = ResearchConfig((300, 301), 4, 2, 1, 8)
        states = []
        experiment(cfg, checkpoint=states.append, stop_after=1)
        state = states[0]
        state["completed"][0]["result"]["lineage"][0]["id"] = "fake"
        with self.assertRaisesRegex(ValueError, "ancestry"):
            experiment(cfg, snapshot=state)
