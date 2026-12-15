import os
from random import Random
import unittest
from aethermind.architecture import create, reference_trace
from aethermind.native_backend import NativeBackend
from aethermind.fast_search import SearchConfig, run, batch_worker, worker
from aethermind.advanced import advanced_episodes
from pathlib import Path
import tempfile


@unittest.skipUnless(os.environ.get("AETHERMIND_TEST_NATIVE"),"native library not requested")
class BatchTests(unittest.TestCase):
    def test_batch_matches_single_exactly(self):
        backend=NativeBackend(os.environ["AETHERMIND_TEST_NATIVE"])
        rng=Random(918)
        gs=[create(rng,n,n-1,n) for n in (1,2,4,8)]
        xs=tuple(tuple((rng.uniform(-1,1),rng.uniform(-1,1)) for _ in range(k)) for k in (1,5,19))
        actual=backend.trace_many(gs,xs)
        self.assertEqual(actual,tuple(tuple(backend.trace(g,x) for x in xs) for g in gs))
        for bad in ((),(((),),),(((float("nan"),0),),)):
            with self.assertRaises(ValueError):
                backend.trace_many(gs,bad)

    def test_metrics_and_batch_size_invariance(self):
        path=os.environ["AETHERMIND_TEST_NATIVE"]
        native=NativeBackend(path)
        rng=Random(27)
        records=[create(rng).record() for _ in range(5)]
        suite=advanced_episodes(77,2,12)
        digest=native.identity["sha256"]
        self.assertEqual(batch_worker((records,suite,path,digest)),
                         [worker((g,suite,path,digest)) for g in records])
        cfg=SearchConfig(1000,8,3,1,8)
        with tempfile.TemporaryDirectory() as tmp:
            a,b=Path(tmp)/"a.db",Path(tmp)/"b.db"
            expected=run(cfg,a,native_path=path,batch_size=1)
            run(cfg,b,native_path=path,batch_size=3,workers=2,stop_after=13)
            self.assertEqual(expected,run(cfg,b,native_path=path,batch_size=8,workers=1))
