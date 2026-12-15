from dataclasses import replace
from contextlib import redirect_stdout, redirect_stderr
from hashlib import sha256
from io import StringIO
from pathlib import Path
from random import Random
import tempfile
import unittest
from unittest.mock import patch
import sys
from aethermind import cli, curriculum, exploration, compute_research, transfer, research_recovery, fast_search
from aethermind.architecture import Architecture, create, resize, reference_trace
from aethermind.evidence_store import Journal, pack
from aethermind.persistence import read_bundle


def invoke(module,*args):
    with patch.object(sys,"argv",[module.__name__,*map(str,args)]), redirect_stdout(StringIO()):
        module.main()


class EngineContractTests(unittest.TestCase):
    def test_architecture_invalid_contracts(self):
        rng=Random(1)
        g=create(rng)
        for kwargs in ({"modules":()},{"modules":(object(),)},{"writes":None},
                       {"writes":((9,0),)},{"routes":((99,0),(0,1))},
                       {"outputs":(9,0)},{"cycles":True},{"cycles":9}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                replace(g,**kwargs)
        for dims in ((0,1,1),(1,9,1),(1,1,0)):
            with self.assertRaises(ValueError):
                create(rng,*dims)
        with self.assertRaises(ValueError):
            resize(g,rng,0,1)
        for xs in ([(2,0)],[(float("nan"),0)],[(1,)]):
            with self.assertRaises(ValueError):
                reference_trace(g,xs)

    def test_resealed_false_metric_detected_by_replay(self):
        cfg=fast_search.SearchConfig(1000,4,1,1,8)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"run.db"
            fast_search.run(cfg,p)
            with Journal(p,fast_search.identity(cfg,None)) as j:
                row=j.rows()[0]
                value=dict(row["metrics"])
                value["brier"]+=.01
                with j.db:
                    j.db.execute("UPDATE candidates SET metrics=?,metrics_digest=? WHERE ordinal=0",pack(value))
            with self.assertRaisesRegex(ValueError,"replay mismatch"):
                fast_search.verify(cfg,p)

    def test_fast_cli_and_error_boundaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"run.db"
            out=Path(tmp)/"result.json"
            args=[p,"--population","4","--generations","2","--episode-count","1","--length","8"]
            invoke(fast_search,*args,"--stop-after","3")
            invoke(fast_search,*args,"--output",out)
            self.assertEqual(read_bundle(out)[1]["result"]["candidate_evaluations"],8)
            invoke(fast_search,*args,"--verify")
            with redirect_stderr(StringIO()),self.assertRaises(SystemExit):
                invoke(fast_search,*args,"--output",p)
            cfg=fast_search.SearchConfig(1000,4,2,1,8)
            for kwargs in ({"workers":0},{"batch_size":33},{"stop_after":0},{"stop_after":2}):
                with self.assertRaises(ValueError):
                    fast_search.run(cfg,p,**kwargs)
            with self.assertRaises(FileNotFoundError):
                fast_search.verify(cfg,Path(tmp)/"missing")
            empty=Path(tmp)/"empty"
            with Journal(empty,fast_search.identity(cfg,None)):
                pass
            with self.assertRaisesRegex(ValueError,"empty journal"):
                fast_search.verify(cfg,empty)

    def test_historical_cli_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"state.json"; out=Path(tmp)/"out.json"
            invoke(cli,"awaken","--population",4,"--generations",2,"--episode-count",1,
                   "--length",8,"--checkpoint",p,"--stop-after",1,"--fixed-strategy","--output",out)
            invoke(cli,"verify",p,"--replay")
            invoke(cli,"resume",p,"--output",out)
            invoke(cli,"verify",out,"--replay")
            invoke(cli,"benchmark","--seeds",100,101,"--population",4,"--generations",2,
                   "--episode-count",1,"--length",8,"--output",out)
            invoke(cli,"verify",out,"--replay")
            with redirect_stderr(StringIO()),self.assertRaises(SystemExit):
                invoke(cli,"resume",p,"--output",p)

    def test_experimental_cli_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/"out.json"
            common=["--seeds",900,901,"--population",4,"--episode-count",1,"--length",8,"--output",out]
            for module,extra in ((curriculum,["--generations",3]),(exploration,["--generations",2]),
                                 (compute_research,["--budget",104]),(transfer,["--budget",104])):
                invoke(module,*common,*extra)
                invoke(module,"--verify",out)
            state=Path(tmp)/"state.json"
            invoke(research_recovery,"run","g5",*common,"--budget",104,"--checkpoint",state,"--stop-after",2)
            invoke(research_recovery,"verify",state)
            invoke(research_recovery,"resume",state,"--output",out)
            invoke(research_recovery,"verify",out)
            with redirect_stderr(StringIO()),self.assertRaises(SystemExit):
                invoke(research_recovery,"run","g5","--generations",4)

    def test_reserved_output_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"run.db"
            for suffix in (".lock","-wal","-shm","-journal"):
                with redirect_stderr(StringIO()),self.assertRaises(SystemExit):
                    invoke(fast_search,p,"--output",str(p)+suffix)
            with redirect_stderr(StringIO()),self.assertRaises(SystemExit):
                invoke(fast_search,p,"--verify","--stop-after",1)
