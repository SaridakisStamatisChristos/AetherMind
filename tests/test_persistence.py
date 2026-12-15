import json
from pathlib import Path
import tempfile
import unittest
from aethermind.cli import verify
from aethermind.evolution import Config, run
from aethermind.persistence import clone_json, publish, read_bundle, seal, unseal, runtime_identity


class PersistenceTests(unittest.TestCase):
    def setUp(self):
        self.config = Config(seed=81, population=8, generations=5, episode_count=2, length=8)

    def test_resume_every_boundary(self):
        for adaptive in (True, False):
            expected = run(self.config, adaptive=adaptive)
            for boundary in range(1, self.config.generations + 1):
                states = []
                stopped = run(self.config, adaptive=adaptive, checkpoint=states.append,
                              stop_after=boundary)
                if boundary < self.config.generations:
                    self.assertIsNone(stopped)
                else:
                    self.assertEqual(stopped, expected)
                snapshot = unseal(seal("checkpoint", states[-1]), "checkpoint")
                self.assertEqual(run(self.config, adaptive=adaptive, snapshot=snapshot), expected)
                self.assertEqual(len(states[0]["history"]), 1)

    def test_disk_roundtrip_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "checkpoint.json"
            d = Path(tmp) / "discovery.json"
            run(self.config, checkpoint=lambda s: publish(p, "checkpoint", s), stop_after=2)
            self.assertEqual(verify(p, True)["replay"], "verified")
            _, state = read_bundle(p, "checkpoint")
            result = run(self.config, snapshot=state)
            publish(d, "discovery", {"runtime": runtime_identity(), "result": result})
            self.assertEqual(verify(d, True)["replay"], "verified")
            self.assertEqual(result, run(self.config))
            self.assertEqual(sorted(x.name for x in Path(tmp).iterdir()),
                             ["checkpoint.json", "discovery.json"])

    def test_tamper_and_kind(self):
        envelope = seal("checkpoint", {"a": 1})
        envelope["payload"]["a"] = 2
        with self.assertRaisesRegex(ValueError, "checksum"):
            unseal(envelope)
        with self.assertRaisesRegex(ValueError, "kind"):
            unseal(seal("checkpoint", {}), "discovery")

    def test_duplicate_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "bad.json"
            p.write_text('{"kind":"checkpoint","kind":"discovery"}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                read_bundle(p)

    def test_semantically_invalid_checkpoint(self):
        states = []
        run(self.config, checkpoint=states.append, stop_after=2)
        for modify in (
            lambda s: s["runtime"].update({"python": "other"}),
            lambda s: s["lineage"][0].update({"id": "bad"}),
            lambda s: s["history"][0].update({"best": -99}),
            lambda s: s["population"].pop(),
            lambda s: s["population"][0].update({"parents": ["unknown"]}),
        ):
            state = clone_json(states[-1])
            modify(state)
            with self.assertRaises(ValueError):
                run(self.config, snapshot=state)
        with self.assertRaisesRegex(ValueError, "configuration"):
            run(Config(seed=82, population=8, generations=5, episode_count=2, length=8),
                snapshot=states[-1])

    def test_resealed_fabrication_detected_by_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "discovery.json"
            result = run(self.config)
            result["holdout"]["mean"] = -1
            publish(p, "discovery", {"runtime": runtime_identity(), "result": result})
            self.assertEqual(verify(p)["integrity"], "verified")
            with self.assertRaisesRegex(ValueError, "replay mismatch"):
                verify(p, True)

    def test_stop_requires_checkpoint(self):
        with self.assertRaises(ValueError):
            run(self.config, stop_after=2)


if __name__ == "__main__":
    unittest.main()
