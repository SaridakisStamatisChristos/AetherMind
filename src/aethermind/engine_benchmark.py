"""Equivalent-workload throughput measurements, not evolutionary quality claims."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
import math
import multiprocessing as mp
import platform
from random import Random
from statistics import median
import sys
from time import perf_counter
from . import accelerated
from .advanced import advanced_episodes
from .fast_search import _evaluate_job
from .flexible import create


def benchmark(count=128,repeats=3,workers=2):
    if not 4<=count<=4096 or not 1<=repeats<=20 or not 1<=workers<=32:
        raise ValueError("benchmark bounds")
    rng=Random(1700)
    genomes=[create(rng) for _ in range(count)]
    suite=advanced_episodes(3400,4,24)
    reference=[accelerated.evaluate(g,suite) for g in genomes]
    modes=[("python-serial","python",1),("python-multicore","python",workers)]
    if accelerated.available():
        modes.extend([("native-serial","native",1),("native-multicore","native",workers)])
    results={}
    for name,backend,n in modes:
        pool=ProcessPoolExecutor(max_workers=n,mp_context=mp.get_context("spawn")) if n>1 else nullcontext(None)
        times=[]
        with pool as executor:
            jobs=[(g.record(),suite,backend) for g in genomes]
            def evaluate():
                return list(map(_evaluate_job,jobs) if executor is None else executor.map(_evaluate_job,jobs,chunksize=4))
            values=evaluate() # warmup excludes process startup
            for _ in range(repeats):
                start=perf_counter();values=evaluate();times.append(perf_counter()-start)
            max_error=max(abs(a["mean"]-b["mean"]) for a,b in zip(reference,values,strict=True))
            if any(not math.isclose(a["tasks"][t],b["tasks"][t],abs_tol=1e-8,rel_tol=1e-8)
                   for a,b in zip(reference,values,strict=True) for t in a["tasks"]):
                raise ValueError("backend score mismatch")
        results[name]={"workers":n,"seconds":times,"median_seconds":median(times),
                       "candidates_per_second":count/median(times),"max_mean_error":max_error}
    baseline=results["python-serial"]["median_seconds"]
    for row in results.values():
        row["speedup_vs_python_serial"]=baseline/row["median_seconds"]
    return {"schema":1,"python":sys.version,"platform":platform.platform(),"processor":platform.processor(),
            "seed":1700,"candidate_count":count,"repeats":repeats,"episode_count":4,"length":24,
            "timing_scope":"warm pool, serialization and candidate evaluation; excludes pool startup and ledger",
            "results":results}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count",type=int,default=128)
    parser.add_argument("--repeats",type=int,default=3)
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    print(json.dumps(benchmark(args.count,args.repeats,args.workers),indent=2))


if __name__=="__main__":
    main()
