from pathlib import Path
import tempfile
import unittest
import sys
import subprocess
import zlib
from hashlib import sha256
from aethermind.fast_search import SearchConfig, run, verify, identity
from aethermind.evidence_store import Journal, pack, unpack, MAX_RECORD_BYTES


class JournalFaultTests(unittest.TestCase):
    def test_bounded_decompression_and_invalid_streams(self):
        raw=b"x"*(MAX_RECORD_BYTES+1)
        with self.assertRaisesRegex(ValueError,"oversized"):
            unpack(zlib.compress(raw),sha256(raw).hexdigest())
        blob,digest=pack({"ok":1})
        for corrupted in (blob+b"x",blob[:-2],b"bad"):
            with self.assertRaises(ValueError):
                unpack(corrupted,digest)
        with self.assertRaisesRegex(ValueError,"size limit"):
            pack({"big":"x"*MAX_RECORD_BYTES})

    def test_prefix_corruption_and_lock(self):
        cfg=SearchConfig(1000,4,3,1,8)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"run.db"
            run(cfg,p,stop_after=3)
            with Journal(p,identity(cfg,None)) as j:
                with self.assertRaisesRegex(RuntimeError,"exclusive journal lock"):
                    Journal(p,identity(cfg,None))
                with j.db:
                    j.db.execute("UPDATE candidates SET metrics=NULL,metrics_digest=NULL WHERE ordinal=1")
            with self.assertRaisesRegex(ValueError,"noncontiguous"):
                run(cfg,p)

    def test_abrupt_exit_after_durable_commit(self):
        cfg=SearchConfig(1000,4,3,1,8)
        with tempfile.TemporaryDirectory() as tmp:
            baseline,p=Path(tmp)/"baseline.db",Path(tmp)/"crash.db"
            expected=run(cfg,baseline)
            code="""import os,sys
from aethermind.fast_search import SearchConfig,run
from aethermind.evidence_store import Journal
original=Journal.commit
def crash(self,ordinal,metrics):
    original(self,ordinal,metrics)
    if ordinal==4:
        os._exit(73)
Journal.commit=crash
run(SearchConfig(1000,4,3,1,8),sys.argv[1])
"""
            child=subprocess.run([sys.executable,"-c",code,str(p)],timeout=60)
            self.assertEqual(child.returncode,73)
            with Journal(p,identity(cfg,None)) as j:
                self.assertEqual(j.count(),5)
                j.audit()
            self.assertEqual(run(cfg,p),expected)
            self.assertEqual(verify(cfg,p)["replay"],"verified")

    def test_uncommitted_transaction_is_rolled_back(self):
        cfg=SearchConfig(1000,4,3,1,8)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"rollback.db"
            run(cfg,p,stop_after=3)
            code="""import os,sys
from aethermind.fast_search import SearchConfig,identity
from aethermind.evidence_store import Journal
j=Journal(sys.argv[1],identity(SearchConfig(1000,4,3,1,8),None))
j.db.execute("BEGIN IMMEDIATE")
j.db.execute("UPDATE candidates SET metrics=NULL,metrics_digest=NULL WHERE ordinal=0")
os._exit(74)
"""
            child=subprocess.run([sys.executable,"-c",code,str(p)],timeout=60)
            self.assertEqual(child.returncode,74)
            with Journal(p,identity(cfg,None)) as j:
                self.assertEqual(j.count(),3)
                j.audit()
            self.assertEqual(verify(cfg,p)["replay"],"verified")

    def test_out_of_order_commit_rejected(self):
        cfg=SearchConfig(1000,4,3,1,8)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"order.db"
            run(cfg,p,stop_after=1)
            with Journal(p,identity(cfg,None)) as j:
                metrics=j.rows(0)[0]["metrics"]
                with self.assertRaisesRegex(ValueError,"contiguous"):
                    j.commit(2,metrics)
                self.assertEqual(j.count(),1)
