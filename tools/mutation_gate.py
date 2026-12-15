"""Small, explicit mutation qualification; not a whole-project mutation score."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
MUTANTS=(
    ("flexible.py","bus = x + self.signals + self.memory",
     "bus = x + (0.,)*len(self.signals) + self.memory",
     "test_fast_engine.FlexibleTests.test_legacy_modular_equivalence"),
    ("flexible.py","return 2+2*modules+j if j < slots else 0",
     "return i if j < slots else 0",
     "test_fast_engine.FlexibleTests.test_resize_preserves_surviving_memory_channel"),
    ("fast_search.py","digest(body)!=hashed","False",
     "test_fast_engine.LedgerTests.test_single_record_checksum"),
)

def invoke(root,test):
    env={**os.environ,"PYTHONPATH":str(root/"src")+os.pathsep+str(root/"tests")}
    return subprocess.run([sys.executable,"-m","unittest",test],cwd=root,env=env,
                          capture_output=True,text=True,timeout=60)

def main():
    for filename,before,after,test in MUTANTS:
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            shutil.copytree(ROOT/"src",root/"src")
            shutil.copytree(ROOT/"tests",root/"tests")
            baseline=invoke(root,test)
            if baseline.returncode:
                raise RuntimeError("baseline failed: "+baseline.stderr)
            path=root/"src"/"aethermind"/filename
            source=path.read_text(encoding="utf-8")
            if source.count(before)!=1:
                raise RuntimeError("mutation site missing or ambiguous")
            path.write_text(source.replace(before,after),encoding="utf-8")
            shutil.rmtree(path.parent/"__pycache__",ignore_errors=True)
            mutant=invoke(root,test)
            if mutant.returncode==0 or "FAIL:" not in mutant.stderr:
                raise RuntimeError("mutant survived or failed unexpectedly: "+mutant.stderr)
            print("KILLED",filename,before,flush=True)
    print(f"{len(MUTANTS)}/{len(MUTANTS)} selected mutants killed")

if __name__=="__main__":
    main()
