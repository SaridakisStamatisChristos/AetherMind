import os
from pathlib import Path
import tempfile
import unittest
from aethermind.fast_search import SearchConfig, run, verify, identity
from aethermind.evidence_store import Journal


class FastSearchTests(unittest.TestCase):
    def test_candidate_recovery_parallel_and_replay(self):
        cfg=SearchConfig(1000,4,3,1,8)
        with tempfile.TemporaryDirectory() as tmp:
            a,b=Path(tmp)/"a.db",Path(tmp)/"b.db"
            expected=run(cfg,a)
            paused=run(cfg,b,stop_after=5)
            self.assertEqual(paused["completed"],5)
            self.assertEqual(verify(cfg,b)["completed"],5)
            actual=run(cfg,b,workers=2)
            self.assertEqual(actual,expected)
            self.assertEqual(verify(cfg,b,workers=2)["replay"],"verified")
            with Journal(b,identity(cfg,None)) as journal:
                self.assertEqual(journal.count(),12)
                for r in journal.rows():
                    self.assertTrue(all(i<r["generation"]*cfg.population for i in r["parents"]))

    def test_reject_incompatible_and_corrupt_journal(self):
        cfg=SearchConfig(1000,4,2,1,8,"flat")
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"run.db"
            run(cfg,p,stop_after=2)
            with self.assertRaisesRegex(ValueError,"incompatible"):
                run(SearchConfig(1001,4,2,1,8,"flat"),p)
            with Journal(p,identity(cfg,None)) as journal:
                with journal.db:
                    journal.db.execute("UPDATE candidates SET metrics_digest='bad' WHERE ordinal=0")
            with self.assertRaisesRegex(ValueError,"checksum"):
                run(cfg,p)

    @unittest.skipUnless(os.environ.get("AETHERMIND_TEST_NATIVE"),"native library not requested")
    def test_native_parallel_recovery(self):
        path=os.environ["AETHERMIND_TEST_NATIVE"]
        cfg=SearchConfig(1000,4,3,1,8)
        with tempfile.TemporaryDirectory() as tmp:
            a,b=Path(tmp)/"a.db",Path(tmp)/"b.db"
            expected=run(cfg,a,native_path=path)
            run(cfg,b,native_path=path,workers=2,stop_after=7)
            self.assertEqual(expected,run(cfg,b,native_path=path,workers=3))
            self.assertEqual(verify(cfg,b,native_path=path)["replay"],"verified")

    def test_invalid_configuration(self):
        with self.assertRaises(ValueError):
            SearchConfig(architecture="unbounded")
        with self.assertRaises(ValueError):
            SearchConfig(population=2)

    def test_pending_generation_replay(self):
        from aethermind.fast_search import SearchState, propose
        cfg=SearchConfig(1000,4,3,1,8)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"pending.db"
            run(cfg,p,stop_after=4)
            with Journal(p,identity(cfg,None)) as journal:
                state=SearchState(cfg.population)
                for row in journal.iter_rows():
                    state.add(row)
                journal.stage(1,propose(cfg,1,state))
            self.assertEqual(verify(cfg,p)["completed"],4)
            self.assertEqual(run(cfg,p)["candidate_evaluations"],12)
