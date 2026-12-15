"""H7: end-to-end search, storage and worker scaling measurements."""
import argparse
import json
import os
from pathlib import Path
import platform
from statistics import median
import tempfile
from time import perf_counter
from aethermind.fast_search import SearchConfig, run, verify, identity
from aethermind.evidence_store import Journal


def library(build):
    names={"aethermind_native.dll","libaethermind_native.so","libaethermind_native.dylib"}
    libs=[p.resolve() for p in Path(build).rglob("*") if p.name in names and p.is_file()]
    if len(libs)!=1:
        raise ValueError(f"expected exactly one native library: {libs}")
    return str(libs[0])


def timed(cfg,path,workers,batch_size,repeat):
    records=[]
    baseline=None
    for _ in range(repeat):
        with tempfile.TemporaryDirectory() as tmp:
            db=Path(tmp)/"run.db"
            start=perf_counter()
            result=run(cfg,db,native_path=path,workers=workers,batch_size=batch_size)
            elapsed=perf_counter()-start
            if baseline is not None and result!=baseline:
                raise AssertionError("same-backend repeat divergence")
            baseline=result
            records.append({"seconds":elapsed,"database_bytes":db.stat().st_size,
                            "candidates_per_second":result["candidate_evaluations"]/elapsed})
    return baseline,records


def experiment(path):
    cfg=SearchConfig(1300,64,3,2,24,"flexible")
    modes=[("python_serial",None,1,1),("python_processes_2",None,2,1),
           ("native_single",path,1,1),("native_batch_8",path,1,8),
           ("native_batch_32",path,1,32),("native_threads_2",path,2,8),
           ("native_threads_4",path,4,8)]
    references={}
    results={}
    for name,p,w,b in modes:
        result,trials=timed(cfg,p,w,b,3)
        kind="python" if p is None else "native"
        if kind in references and result!=references[kind]:
            raise AssertionError(f"execution-mode divergence: {name}")
        references[kind]=result
        results[name]={"trials":trials,"median_seconds":median(x["seconds"] for x in trials),
                       "median_database_bytes":median(x["database_bytes"] for x in trials),
                       "champion_id":result["champion_id"],"journal_sha256":result["journal_sha256"],
                       "candidates":result["candidate_evaluations"],"spent":result["spent"]}
    base=results["python_serial"]["median_seconds"]
    for row in results.values():
        row["speedup_vs_python_serial"]=base/row["median_seconds"]
    stress_cfg=SearchConfig(1301,512,4,1,12,"flexible")
    with tempfile.TemporaryDirectory() as tmp:
        db=Path(tmp)/"stress.db"
        start=perf_counter()
        paused=run(stress_cfg,db,native_path=path,workers=2,batch_size=16,stop_after=777)
        if paused["completed"]!=777:
            raise AssertionError("incorrect stress pause")
        result=run(stress_cfg,db,native_path=path,workers=4,batch_size=32)
        elapsed=perf_counter()-start
        check=verify(stress_cfg,db,native_path=path,workers=2)
        with Journal(db,identity(stress_cfg,path)) as journal:
            if journal.count()!=2048 or journal.proposal_count()!=2048:
                raise AssertionError("stress ledger mismatch")
        stress={"seconds_including_resume":elapsed,"candidates":2048,
                "database_bytes":db.stat().st_size,"unique_genomes":result["unique_genomes"],
                "spent":result["spent"],"journal_sha256":result["journal_sha256"],"replay":check}
    return {"schema":1,"platform":platform.platform(),"cpu_count":os.cpu_count(),
            "config":references["native"]["config"],"same_backend_parity":"passed",
            "cross_backend_champion_identity_required":False,"results":results,"stress":stress}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build")
    parser.add_argument("--output",default="results/scaling.json")
    args=parser.parse_args()
    result=experiment(library(args.build))
    out=Path(args.output)
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
