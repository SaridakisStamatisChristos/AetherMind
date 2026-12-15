"""Targeted fault-injection checks for critical new invariants.

This is a finite explicit mutation suite, not a general mutation-testing score.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
MUTANTS=(
    ("architecture.py","return 2+new_n+slot if slot < slots","return 2+old_n+slot if slot < slots","test_architecture.py"),
    ("evidence_store.py","if sha256(raw).hexdigest() != digest:","if False:","test_fast_search.py"),
    ("fast_search.py",'if self.architecture not in ("flat","flexible"):','if False:','test_fast_search.py'),
    ("fast_search.py","if spent+units>cfg.compute_cap:","if spent+units>=cfg.compute_cap:","test_fast_budget.py"),
    ("evidence_store.py","if pending is None or pending[0]!=ordinal:","if False:","test_journal_faults.py"),
    ("evidence_store.py","or (done and last!=done-1):",":","test_journal_faults.py"),
    ("fast_search.py","if actual!=expected:","if False:","test_engine_contracts.py"),
    ("architecture.py","if not pairs(self.routes, len(self.modules), 2+n+len(self.writes)):","if False:","test_engine_contracts.py"),
)
# Third mutant deliberately tests configuration contract via a dedicated test.
def main():
    rows=[]
    for name,old,new,test in MUTANTS:
        with tempfile.TemporaryDirectory() as tmp:
            src=Path(tmp)/"src"
            shutil.copytree(ROOT/"src",src)
            target=src/"aethermind"/name
            text=target.read_text(encoding="utf-8")
            if text.count(old)!=1:
                raise ValueError(f"mutation anchor mismatch: {name}")
            target.write_text(text.replace(old,new,1),encoding="utf-8")
            env={**os.environ,"PYTHONPATH":str(src)}
            env.pop("AETHERMIND_TEST_NATIVE",None)
            result=subprocess.run([sys.executable,"-m","unittest","discover","-s",str(ROOT/"tests"),"-p",test],
                                  cwd=tmp,env=env,text=True,capture_output=True,timeout=120)
            killed=result.returncode!=0 and "FAILED (" in result.stderr
            rows.append({"module":name,"mutation":old,"test":test,"killed":killed})
            if not killed:
                print(result.stdout,result.stderr)
    print(json.dumps({"schema":1,"mutants":rows},indent=2))
    if not all(r["killed"] for r in rows):
        raise SystemExit("surviving targeted mutant")

if __name__=="__main__":
    main()
