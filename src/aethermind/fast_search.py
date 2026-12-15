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
from collections import deque
from itertools import zip_longest
from multiprocessing import get_context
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
    compute_cap: int | None = None

    def __post_init__(self):
        Config(self.seed,self.population,self.generations,self.episode_count,self.length,
               "advanced",objective="performance")
        if self.architecture not in ("flat","flexible"):
            raise ValueError("unknown architecture mode")
        if self.population*self.generations > 100000:
            raise ValueError("candidate limit exceeded")
        if self.compute_cap is not None and (type(self.compute_cap) is not int or
                self.compute_cap < (4 if self.architecture=="flat" else 39)*self.sensory_steps):
            raise ValueError("compute cap must cover at least one initial candidate")

    @property
    def sensory_steps(self):
        return len(TASKS)*self.episode_count*self.length


@lru_cache(maxsize=4)
def backend(path, expected_digest):
    native = NativeBackend(path)
    if native.identity["sha256"] != expected_digest:
        raise ValueError("native binary changed")
    return native


def score_traces(genome, suite, traces):
    losses = {t:[] for t in TASKS}
    confidence, correctness = [], []
    steps = 0
    for ep,values in zip(suite,traces,strict=True):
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


def evaluate(genome, suite, native_path=None, digest=None):
    trace = reference_trace if native_path is None else backend(native_path,digest).trace
    return score_traces(genome,suite,(trace(genome,ep.inputs) for ep in suite))


def batch_worker(args):
    records,suite,path,digest=args
    gs=tuple(Architecture.from_record(r) for r in records)
    traces=backend(path,digest).trace_many(gs,tuple(ep.inputs for ep in suite))
    return [score_traces(g,suite,t) for g,t in zip(gs,traces,strict=True)]


def evaluate_missing(missing,suite,path,digest,executor,batch_size):
    if path is None or batch_size==1:
        args=[(r["genome"],suite,path,digest) for r in missing]
        yield from (map(worker,args) if executor is None else executor.map(worker,args))
        return
    steps=sum(len(ep.inputs) for ep in suite)
    # Bound output allocation even for the largest permitted episode suites.
    size=min(batch_size,1048576//steps)
    args=[([r["genome"] for r in missing[i:i+size]],suite,path,digest)
          for i in range(0,len(missing),size)]
    for batch in (map(batch_worker,args) if executor is None else executor.map(batch_worker,args)):
        yield from batch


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


class SearchState:
    """Bounded selection state rebuilt from the transactional journal."""
    def __init__(self,population):
        self.recent=deque(maxlen=population)
        self.champion=None
        self.specialists={}
        self.count=0
        self.node_steps=0
        self.memory_updates=0

    def add(self,row):
        if row["ordinal"]!=self.count or row["metrics"] is None:
            raise ValueError("incomplete or noncontiguous history")
        metrics=row["metrics"]
        self.recent.append(row)
        if self.champion is None or rank(row)>rank(self.champion):
            self.champion=row
        for t in TASKS:
            best=self.specialists.get(t)
            if best is None or (metrics["tasks"][t],*rank(row))>(best["metrics"]["tasks"][t],*rank(best)):
                self.specialists[t]=row
        self.count+=1
        self.node_steps+=metrics["node_steps"]
        self.memory_updates+=metrics["memory_slot_updates"]

    def pool(self):
        rows={r["ordinal"]:r for r in self.recent}
        for t in TASKS:
            row=self.specialists[t]
            rows[row["ordinal"]]=row
        rows[self.champion["ordinal"]]=self.champion
        return rows


def propose(cfg,generation,state):
    if state.count!=generation*cfg.population:
        raise ValueError("incomplete preceding history")
    rows=[]
    pool=state.pool() if generation else {}
    champion=state.champion
    for slot in range(cfg.population):
        rng=rng_for(cfg.seed,generation,slot)
        parents=[]
        if generation==0 or (slot>0 and rng.random()<.08):
            g=initial(cfg,rng); op="genesis" if generation==0 else "immigrant"
        elif slot==0:
            winner=champion
            g=Architecture.from_record(winner["genome"])
            parents=[winner["ordinal"]]; op="elite"
        else:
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


def cost(row,cfg):
    g=Architecture.from_record(row["genome"])
    return g.units_per_step*cfg.sensory_steps


def affordable(cfg, proposals, spent):
    """Stop at the first unaffordable proposal; no cheap-candidate retry."""
    if cfg.compute_cap is None:
        return proposals,None
    for i,row in enumerate(proposals):
        units=cost(row,cfg)
        if spent+units>cfg.compute_cap:
            return proposals[:i],{"ordinal":row["ordinal"],"id":row["id"],"cost":units}
        spent+=units
    return proposals,None


def check_cost(cfg,row,metrics):
    g=Architecture.from_record(row["genome"])
    if (metrics["node_steps"]!=g.cycles*sum(len(m.nodes) for m in g.modules)*cfg.sensory_steps
            or metrics["memory_slot_updates"]!=len(g.writes)*cfg.sensory_steps):
        raise ValueError("candidate compute ledger mismatch")


def run(cfg, database, *, native_path=None, workers=1, stop_after=None, batch_size=8):
    if type(workers) is not int or not 1<=workers<=64:
        raise ValueError("workers outside [1,64]")
    if type(batch_size) is not int or not 1<=batch_size<=32:
        raise ValueError("batch size outside [1,32]")
    total=cfg.population*cfg.generations
    if stop_after is not None and (type(stop_after) is not int or not 1<=stop_after<=total):
        raise ValueError("invalid stop boundary")
    path=None if native_path is None else str(Path(native_path).resolve(strict=True))
    meta=identity(cfg,path)
    digest=None if path is None else meta["backend"]["sha256"]
    suite=advanced_episodes(cfg.seed*2,cfg.episode_count,cfg.length)
    pool_cls=ProcessPoolExecutor if path is None else ThreadPoolExecutor
    options={"mp_context":get_context("spawn")} if path is None else {}
    executor=pool_cls(max_workers=workers,**options) if workers>1 else None
    try:
        with Journal(database,meta) as journal:
            count=journal.count()
            target=total if stop_after is None else stop_after
            if count>target:
                raise ValueError("stop boundary precedes saved work")
            state=SearchState(cfg.population)
            rejected=None
            for generation in range(cfg.generations):
                proposals,rejected=affordable(cfg,propose(cfg,generation,state),
                                              state.node_steps+state.memory_updates)
                journal.stage(generation,proposals)
                saved=journal.rows(generation)
                missing=[r for r in saved if r["metrics"] is None][:target-count]
                metrics=evaluate_missing(missing,suite,path,digest,executor,batch_size)
                for row,value in zip(missing,metrics,strict=True):
                    check_cost(cfg,row,value)
                    journal.commit(row["ordinal"],value)
                    count+=1
                finished=journal.rows(generation)
                if count==target and count<total and (rejected is None or any(r["metrics"] is None for r in finished)):
                    return {"status":"paused","completed":count,"journal_sha256":journal.digest()}
                if any(r["metrics"] is None for r in finished):
                    raise ValueError("incomplete generation")
                for row in finished:
                    check_cost(cfg,row,row["metrics"])
                    state.add(row)
                if rejected is not None:
                    break
            if (state.count!=journal.proposal_count() or state.count!=journal.count() or
                    (rejected is None and state.count!=total)):
                raise ValueError("unexpected journal rows")
            champion=state.champion
            holdout=advanced_episodes(cfg.seed*2+1,cfg.episode_count*2,cfg.length)
            result={"status":"completed","config":asdict(cfg),"backend":meta["backend"],
                    "candidate_evaluations":state.count,"champion_id":champion["id"],
                    "champion":champion["genome"],"train":champion["metrics"],
                    "holdout":evaluate(Architecture.from_record(champion["genome"]),holdout,path,digest),
                    "training_node_steps":state.node_steps,
                    "training_memory_slot_updates":state.memory_updates,
                    "unique_genomes":journal.unique_count(),"journal_sha256":journal.digest(),
                    "compute_cap":cfg.compute_cap,"spent":state.node_steps+state.memory_updates,
                    "first_unaffordable":rejected,
                    "termination":"compute_cap" if rejected is not None else "candidate_limit"}
            if cfg.compute_cap is not None and result["spent"]>cfg.compute_cap:
                raise ValueError("compute cap exceeded")
            return result
    finally:
        if executor is not None:
            executor.shutdown(wait=True,cancel_futures=True)


def verify(cfg,database,*,native_path=None,workers=1):
    meta=identity(cfg,native_path)
    # Open only an existing journal; verification replays separately.
    if not Path(database).is_file():
        raise FileNotFoundError(database)
    with Journal(database,meta) as original:
        original.audit()
        count=original.count()
        if not count:
            raise ValueError("empty journal")
        with tempfile.TemporaryDirectory() as tmp:
            other=Path(tmp)/"replay.sqlite"
            result=run(cfg,other,native_path=native_path,workers=workers,stop_after=count)
            with Journal(other,meta) as replay:
                state=SearchState(cfg.population)
                extra=None
                offset=0
                for actual,expected in zip_longest(original.iter_rows(),replay.iter_rows()):
                    if expected is not None:
                        if actual!=expected:
                            raise ValueError("journal replay mismatch")
                        if expected["metrics"] is not None:
                            state.add(expected)
                        continue
                    # A crash can stage the next complete generation before
                    # committing a candidate. Validate that pending batch too.
                    if extra is None:
                        if count%cfg.population or count>=cfg.population*cfg.generations:
                            raise ValueError("unexpected pending proposals")
                        proposed,_=affordable(cfg,propose(cfg,count//cfg.population,state),
                                              state.node_steps+state.memory_updates)
                        extra=[{**r,"metrics":None} for r in proposed]
                    if offset>=len(extra) or actual!=extra[offset]:
                        raise ValueError("journal pending proposal mismatch")
                    offset+=1
                if extra is not None and offset!=len(extra):
                    raise ValueError("incomplete pending batch")
    return {"replay":"verified","completed":count,"status":result["status"]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database")
    parser.add_argument("--native",help="trusted local native shared library")
    parser.add_argument("--workers",type=int,default=1)
    parser.add_argument("--batch-size",type=int,default=8)
    parser.add_argument("--seed",type=int,default=1000)
    parser.add_argument("--population",type=int,default=32)
    parser.add_argument("--generations",type=int,default=30)
    parser.add_argument("--episode-count",type=int,default=4)
    parser.add_argument("--length",type=int,default=24)
    parser.add_argument("--architecture",choices=("flat","flexible"),default="flexible")
    parser.add_argument("--stop-after",type=int)
    parser.add_argument("--compute-cap",type=int,help="logical training node and memory updates")
    parser.add_argument("--verify",action="store_true")
    parser.add_argument("--output")
    args=parser.parse_args()
    cfg=SearchConfig(args.seed,args.population,args.generations,args.episode_count,args.length,args.architecture,args.compute_cap)
    database=Path(args.database).resolve()
    reserved={Path(str(database)+suffix).resolve() for suffix in ("",".lock","-wal","-shm","-journal")}
    if args.output and Path(args.output).resolve() in reserved:
        parser.error("output must not overwrite the database or its sidecars")
    if args.verify and args.stop_after is not None:
        parser.error("--stop-after is not valid with --verify")
    result=(verify(cfg,args.database,native_path=args.native,workers=args.workers) if args.verify else
            run(cfg,args.database,native_path=args.native,workers=args.workers,stop_after=args.stop_after,batch_size=args.batch_size))
    if args.output:
        publish(args.output,"discovery",{"runtime":identity(cfg,args.native),"result":result})
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
