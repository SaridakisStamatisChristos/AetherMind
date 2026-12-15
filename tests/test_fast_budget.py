from pathlib import Path
import tempfile
import unittest
from aethermind.fast_search import SearchConfig, run, verify, identity, cost
from aethermind.evidence_store import Journal


class ComputeCapTests(unittest.TestCase):
    def test_exact_cap_and_partial_generation(self):
        for cap,n in ((128,1),(640,5),(1024,8)):
            cfg=SearchConfig(1000,4,3,1,8,"flat",cap)
            # Flat mutations can change graph size after generation zero.
            with tempfile.TemporaryDirectory() as tmp:
                p=Path(tmp)/"run.db"
                result=run(cfg,p,workers=2)
                self.assertLessEqual(result["spent"],cap)
                self.assertEqual(result["termination"],"compute_cap")
                self.assertLess(cap-result["spent"],result["first_unaffordable"]["cost"])
                if cap==128:
                    self.assertEqual(result["candidate_evaluations"],n)
                with Journal(p,identity(cfg,None)) as j:
                    self.assertEqual(sum(cost(r,cfg) for r in j.iter_rows()),result["spent"])
                    self.assertEqual(j.count(),result["candidate_evaluations"])
                self.assertEqual(verify(cfg,p)["replay"],"verified")
                self.assertEqual(run(cfg,p),result)

    def test_resume_under_cap(self):
        cfg=SearchConfig(1000,8,4,1,8,"flexible",3000)
        with tempfile.TemporaryDirectory() as tmp:
            a,b=Path(tmp)/"a.db",Path(tmp)/"b.db"
            expected=run(cfg,a)
            self.assertGreater(expected["candidate_evaluations"],1)
            run(cfg,b,stop_after=1)
            self.assertEqual(run(cfg,b,workers=2),expected)
            self.assertEqual(verify(cfg,b)["replay"],"verified")

    def test_candidate_limit_and_invalid_caps(self):
        for cap in (True,0,127):
            with self.assertRaises(ValueError):
                SearchConfig(1000,4,1,1,8,"flat",cap)
        cfg=SearchConfig(1000,4,1,1,8,"flat",100000)
        with tempfile.TemporaryDirectory() as tmp:
            result=run(cfg,Path(tmp)/"run.db")
            self.assertEqual(result["termination"],"candidate_limit")
            self.assertEqual(result["spent"],512)
