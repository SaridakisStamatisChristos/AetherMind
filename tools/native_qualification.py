"""Compile externally, run native qualification and report actual timings."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import json
import os
from pathlib import Path
import platform
from random import Random
import subprocess
import sys
from time import perf_counter
from statistics import median
from aethermind.advanced import advanced_episodes
from aethermind.architecture import create
from aethermind.fast_search import worker
from aethermind.native_backend import native_identity


def timed(args, kind, workers):
    start=perf_counter()
    if workers==1:
        result=list(map(worker,args))
    else:
        cls=ThreadPoolExecutor if kind=="native" else ProcessPoolExecutor
        with cls(max_workers=workers) as pool:
            result=list(pool.map(worker,args))
    return perf_counter()-start,result


def benchmark(path):
    rng=Random(8137)
    suite=advanced_episodes(8137,4,48)
    records=[create(rng,2,2,2).record() for _ in range(96)]
    digest=native_identity(path)["sha256"]
    python=[(g,suite,None,None) for g in records]
    native=[(g,suite,path,digest) for g in records]
    modes=(("python_serial",python,"python",1),("python_processes",python,"python",2),
           ("native_serial",native,"native",1),("native_threads",native,"native",2))
    results={}
    reference=None
    for name,args,kind,workers in modes:
        times=[]
        for _ in range(3):
            elapsed,values=timed(args,kind,workers)
            times.append(elapsed)
            if reference is None:
                reference=values
            for expected,actual in zip(reference,values,strict=True):
                for key in ("mean","accuracy","brier"):
                    if abs(expected[key]-actual[key])>1e-9:
                        raise AssertionError(f"metric divergence: {name} {key}")
                for task in expected["tasks"]:
                    if abs(expected["tasks"][task]-actual["tasks"][task])>1e-9:
                        raise AssertionError(f"task divergence: {name} {task}")
                for key in ("node_steps","memory_slot_updates"):
                    if expected[key]!=actual[key]:
                        raise AssertionError(f"counter divergence: {name} {key}")
        results[name]={"seconds":times,"median_seconds":median(times),
                       "candidates_per_second":len(records)/median(times)}
    base=results["python_serial"]["median_seconds"]
    for row in results.values():
        row["speedup_vs_python_serial"]=base/row["median_seconds"]
    return {"schema":1,"python":sys.version,"platform":platform.platform(),
            "machine":platform.machine(),"cpu_count":os.cpu_count(),
            "native":native_identity(path),"candidate_count":len(records),"episode_count":4,
            "length":48,"timings_include_worker_startup":True,"metric_parity":"passed","results":results}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build")
    parser.add_argument("--output",default="results/native-qualification.json")
    args=parser.parse_args()
    names={"aethermind_native.dll","libaethermind_native.so","libaethermind_native.dylib"}
    libs=[p.resolve() for p in Path(args.build).rglob("*") if p.name in names and p.is_file()]
    if len(libs)!=1:
        raise ValueError(f"expected exactly one native library, got {libs}")
    path=str(libs[0])
    env={**os.environ,"AETHERMIND_TEST_NATIVE":path}
    subprocess.check_call([sys.executable,"-m","unittest","discover","-s","tests","-v"],env=env)
    result=benchmark(path)
    out=Path(args.output)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
