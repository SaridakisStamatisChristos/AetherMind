"""Deterministic parallel generational search with candidate-level recovery.

Native evaluation is explicit and optional. A single coordinator commits
results in proposal order, so worker scheduling cannot change evolution.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean
import tempfile
from .advanced import TASKS, advanced_episodes
from .architecture import Architecture, create, vary, reference_trace
from .evidence_store import Journal
from .evolution import Config
from .exploration import lexicase
from .genome import ADVANCED_OPS, genesis, mutate, recombine
from .native_backend import NativeBackend, native_identity
from .persistence import canonical, publish, runtime_identity


@dataclass(frozen=True)
class SearchConfig:
    seed: int = 1000
    population: int = 32
    generations: int = 30
    episode_count: int = 4
    length: int = 24
    architecture: str = "flexible"

    def __post_init__(self):
        Config(self.seed,self.population,self.generations,self.episode_count,self.length,
               "advanced",objective="performance")
        if self.architecture not in ("flat","flexible"):
            raise ValueError("unknown architecture mode")
        if self.population*self.generations > 100000:
            raise ValueError("candidate limit exceeded")


@lru_cache(maxsize=4)
def backend(path, expected_digest):
    native = NativeBackend(path)
    if native.identity["sha256"] != expected_digest:
        raise ValueError("native binary changed")
    return native


def evaluate(genome, suite, native_path=None, digest=None):
    trace = reference_trace if native_path is None else backend(native_path,digest).trace
    losses = {t:[] for t in TASKS}
    confidence, correctness = [], []
    steps = 0
    for ep in suite:
        values = trace(genome,ep.inputs)
        steps += len(values)
        for (y,c), target in zip(values,ep.targets,strict=True):
            if target is not None:
                losses[ep.task].append((y-target)**2/4)
                correctness.append(float(abs(y-target)<=.5))
                confidence.append((c+1)/2)
    tasks = {t:1-mean(v) for t,v in losses.items()}
    return {"tasks":tasks,"mean":mean(tasks.values()),"accuracy":mean(correctness),
            "brier":mean((p-y)**2 for p,y in zip(confidence,correctness,strict=True)),
            "node_steps":steps*genome.cycles*sum(len(g.nodes) for g in genome.modules),
            "memory_slot_updates":steps*len(genome.writes)}


def worker(args):
    record,suite,path,digest = args
    return evaluate(Architecture.from_record(record),suite,path,digest)


def identity(cfg,native_path):
    rt = runtime_identity()
    root = Path(__file__).parent
    for name in ("architecture.py","native_backend.py","fast_search.py","evidence_store.py","exploration.py"):
        rt["sources"][name]=sha256((root/name).read_bytes()).hexdigest()
    return {"schema":1,"config":asdict(cfg),"runtime":rt,
            "backend":None if native_path is None else native_identity(native_path)}


def rng_for(seed,generation,slot):
    return Random(int.from_bytes(sha256(canonical([seed,generation,slot])).digest(),"big"))


def initial(cfg,rng):
    if cfg.architecture=="flat":
        return Architecture.from_flat(genesis(rng,ops=ADVANCED_OPS))
    return create(rng,rng.randint(1,3),rng.randint(0,3),rng.randint(1,3))


def rank(row):
    return row["metrics"]["mean"],row["id"],-row["ordinal"]


def propose(cfg,generation,history):
    if generation and (not history or any(r["metrics"] is None for r in history)):
        raise ValueError("incomplete preceding history")
    rows=[]
    for slot in range(cfg.population):
        rng=rng_for(cfg.seed,generation,slot)
        parents=[]
        if generation==0 or (slot>0 and rng.random()<.08):
            g=initial(cfg,rng); op="genesis" if generation==0 else "immigrant"
        elif slot==0:
            winner=max(history,key=rank)
            g=Architecture.from_record(winner["genome"])
            parents=[winner["ordinal"]]; op="elite"
        else:
            recent=history[-cfg.population:]
            # Retain exact task specialists and a global champion.
            pool={r["ordinal"]:r for r in recent}
            for t in TASKS:
                best=max(history,key=lambda r:(r["metrics"]["tasks"][t],*rank(r)))
                pool[best["ordinal"]]=best
            champion=max(history,key=rank)
            pool[champion["ordinal"]]=champion
            candidates=[(r,r["metrics"],r["id"]) for r in pool.values()]
            parent=lexicase(candidates,rng)[0]
            g=Architecture.from_record(parent["genome"])
            parents=[parent["ordinal"]]
            donor=None
            if rng.random()<.15:
                d=rng.choice(list(pool.values()))
                donor=Architecture.from_record(d["genome"])
                parents.append(d["ordinal"])
            if cfg.architecture=="flat":
                graph=(recombine(g.modules[0],donor.modules[0],rng) if donor else
                       mutate(g.modules[0],rng,"mixed",ops=ADVANCED_OPS))
                g=Architecture.from_flat(graph)
            else:
                g=vary(g,rng,donor=donor)
            op="fusion" if donor else "mutation"
        rows.append({"ordinal":generation*cfg.population+slot,"generation":generation,
                     "id":g.identity,"genome":g.record(),"parents":parents,"operator":op})
    return rows


def run(cfg, database, *, native_path=None, workers=1, stop_after=None):
    if type(workers) is not int or not 1<=workers<=64:
        raise ValueError("workers outside [1,64]")
    total=cfg.population*cfg.generations
    if stop_after is not None and (type(stop_after) is not int or not 1<=stop_after<=total):
        raise ValueError("invalid stop boundary")
    path=None if native_path is None else str(Path(native_path).resolve(strict=True))
    meta=identity(cfg,path)
    digest=None if path is None else meta["backend"]["sha256"]
    suite=advanced_episodes(cfg.seed*2,cfg.episode_count,cfg.length)
    pool_cls=ProcessPoolExecutor if path is None else ThreadPoolExecutor
    executor=pool_cls(max_workers=workers) if workers>1 else None
    try:
        with Journal(database,meta) as journal:
            count=journal.count()
            target=total if stop_after is None else stop_after
            if count>target:
                raise ValueError("stop boundary precedes saved work")
            history=[]
            for generation in range(cfg.generations):
                proposals=propose(cfg,generation,history)
                journal.stage(generation,proposals)
                saved=journal.rows(generation)
                missing=[r for r in saved if r["metrics"] is None][:target-count]
                args=[(r["genome"],suite,path,digest) for r in missing]
                metrics=map(worker,args) if executor is None else executor.map(worker,args)
                for row,value in zip(missing,metrics,strict=True):
                    journal.commit(row["ordinal"],value)
                    count+=1
                if count==target and count<total:
                    return {"status":"paused","completed":count,"journal_sha256":journal.digest()}
                finished=journal.rows(generation)
                if any(r["metrics"] is None for r in finished):
                    raise ValueError("incomplete generation")
                history.extend(finished)
            if len(history)!=total or journal.rows()!=history:
                raise ValueError("unexpected journal rows")
            champion=max(history,key=rank)
            holdout=advanced_episodes(cfg.seed*2+1,cfg.episode_count*2,cfg.length)
            result={"status":"completed","config":asdict(cfg),"backend":meta["backend"],
                    "candidate_evaluations":total,"champion_id":champion["id"],
                    "champion":champion["genome"],"train":champion["metrics"],
                    "holdout":evaluate(Architecture.from_record(champion["genome"]),holdout,path,digest),
                    "training_node_steps":sum(r["metrics"]["node_steps"] for r in history),
                    "training_memory_slot_updates":sum(r["metrics"]["memory_slot_updates"] for r in history),
                    "unique_genomes":len({r["id"] for r in history}),"journal_sha256":journal.digest()}
            return result
    finally:
        if executor is not None:
            executor.shutdown(wait=True,cancel_futures=True)


def verify(cfg,database,*,native_path=None,workers=1):
    meta=identity(cfg,native_path)
    # Open only an existing journal; verification replays separately.
    if not Path(database).is_file():
        raise FileNotFoundError(database)
    with Journal(database,meta) as journal:
        original=journal.rows()
        count=journal.count()
    if not count:
        raise ValueError("empty journal")
    with tempfile.TemporaryDirectory() as tmp:
        other=Path(tmp)/"replay.sqlite"
        result=run(cfg,other,native_path=native_path,workers=workers,stop_after=count)
        with Journal(other,meta) as journal:
            replay=journal.rows()
        # A crash can stage the following generation without committing a
        # candidate. Verify its proposals too, without evaluating them.
        if len(original)>len(replay):
            if len(original)-len(replay)!=cfg.population or count%cfg.population:
                raise ValueError("unexpected pending proposals")
            generation=count//cfg.population
            expected=[{**r,"metrics":None} for r in propose(cfg,generation,replay)]
            replay+=expected
        if original!=replay:
            raise ValueError("journal replay mismatch")
    return {"replay":"verified","completed":count,"status":result["status"]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database")
    parser.add_argument("--native",help="trusted local native shared library")
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--seed",type=int,default=1000)
    parser.add_argument("--population",type=int,default=32)
    parser.add_argument("--generations",type=int,default=30)
    parser.add_argument("--episode-count",type=int,default=4)
    parser.add_argument("--length",type=int,default=24)
    parser.add_argument("--architecture",choices=("flat","flexible"),default="flexible")
    parser.add_argument("--stop-after",type=int)
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--output")
    args=parser.parse_args()
    cfg=SearchConfig(args.seed,args.population,args.generations,args.episode_count,args.length,args.architecture)
    if args.output and Path(args.output).resolve()==Path(args.database).resolve():
        parser.error("output and database must differ")
    result=(verify(cfg,args.database,native_path=args.native,workers=args.workers) if args.verify else
            run(cfg,args.database,native_path=args.native,workers=args.workers,stop_after=args.stop_after))
    if args.output:
        publish(args.output,"discovery",{"runtime":identity(cfg,args.native),"result":result})
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
