import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch
from aethermind import curriculum, exploration, compute_research, transfer
from aethermind.persistence import publish, clone_json
from aethermind.research_recovery import CAMPAIGNS, run, bundle, verify


def configs():
    return {
        "g3": curriculum.CurriculumConfig((400, 401), 4, 3, 1, 8),
        "g4": exploration.ExplorationConfig((500, 501), 4, 2, 1, 8),
        "g5": compute_research.ComputeConfig((800, 801), 4, 1, 8, 104),
        "g6": transfer.TransferConfig((900, 901), 4, 1, 8, 104),
    }


class ExtendedRecoveryTests(unittest.TestCase):
    def test_exact_results_and_skip_completed(self):
        for campaign, cfg in configs().items():
            with self.subTest(campaign=campaign):
                module, _ = CAMPAIGNS[campaign]
                expected = module.experiment(cfg)
                states = []
                self.assertIsNone(run(campaign, cfg, checkpoint=states.append, stop_after=2))
                self.assertEqual(len(states[0]["completed"]), 1)
                with patch.object(module, "search", wraps=module.search) as search:
                    self.assertEqual(run(campaign, cfg, snapshot=states[-1]), expected)
                    self.assertEqual(search.call_count, len(cfg.seeds)*len(module.METHODS)-2)

    def test_completed_checkpoint_and_replay(self):
        for campaign, cfg in configs().items():
            with self.subTest(campaign=campaign), tempfile.TemporaryDirectory() as tmp:
                state, out = Path(tmp)/"state.json", Path(tmp)/"result.json"
                snapshots = []
                result = run(campaign, cfg, checkpoint=snapshots.append)
                publish(state, "checkpoint", snapshots[-1])
                self.assertEqual(verify(state)["replay"], "verified")
                module, _ = CAMPAIGNS[campaign]
                with patch.object(module, "search", side_effect=AssertionError("unexpected recomputation")):
                    self.assertEqual(run(campaign, cfg, snapshot=snapshots[-1]), result)
                publish(out, "discovery", bundle(campaign, result))
                self.assertEqual(verify(out)["replay"], "verified")

    def test_invalid_prefix_and_resealed_false_metrics(self):
        cfg = configs()["g5"]
        states = []
        run("g5", cfg, checkpoint=states.append, stop_after=1)
        bad = clone_json(states[-1])
        bad["completed"][0]["result"]["lineage"][0]["cost"] += 1
        with self.assertRaisesRegex(ValueError, "ledger"):
            run("g5", cfg, snapshot=bad)
        bad = clone_json(states[-1])
        bad["completed"][0]["method"] = "modular_random"
        with self.assertRaisesRegex(ValueError, "order"):
            run("g5", cfg, snapshot=bad)
        bad = clone_json(states[-1])
        bad["completed"][0]["result"]["holdout"]["mean"] = -1
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)/"bad.json"
            publish(p, "checkpoint", bad)
            with self.assertRaisesRegex(ValueError, "replay mismatch"):
                verify(p)

    def test_invalid_boundaries(self):
        cfg = configs()["g3"]
        with self.assertRaises(ValueError):
            run("g3", cfg, stop_after=1)
        with self.assertRaises(ValueError):
            run("g3", cfg, checkpoint=lambda s: None, stop_after=0)
        with self.assertRaises(ValueError):
            run("g4", cfg)
