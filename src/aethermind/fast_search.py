"""Deterministic generational search with incremental candidate-level recovery.

Only the coordinator writes SQLite; worker results commit in plan order.
Historical campaign algorithms are not modified.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing, nullcontext
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path
from random import Random
import sqlite3
from . import accelerated
from .advanced import advanced_episodes
from .exploration import lexicase
from .flexible import FlexibleGenome, create, vary
from .persistence import canonical, runtime_identity

SCHEMA = 1
ZERO = "0"*64


@dataclass(frozen=True)
class SearchConfig:
    seed: int = 1000
    population: int = 48
    generations: int = 40
    episode_count: int = 4
    length: int = 24
    profile: str = "flexible"
    backend: str = "python"
    selection: str = "lexicase"

    def __post_init__(self):
        if any(type(x) is not int for x in (self.seed,self.population,self.generations,
                                            self.episode_count,self.length)):
            raise ValueError("integer configuration required")
        if (self.seed<0 or not 4<=self.population<=512 or not 1<=self.generations<=1000
                or self.population*self.generations>100000 or not 1<=self.episode_count<=64
                or not 4<=self.length<=512):
            raise ValueError("configuration outside bounded search limits")
        if self.profile not in ("flat","modular","flexible") or self.selection not in ("lexicase","elite"):
            raise ValueError("unknown search mode")
        if self.backend not in ("python","native"):
            raise ValueError("unknown backend")
        if self.backend=="native" and not accelerated.available():
            raise RuntimeError("native backend unavailable")


def identity(cfg):
    value=runtime_identity()
    root=Path(__file__).parent
    for name in ("flexible.py","accelerated.py","fast_search.py","exploration.py","modular.py",
                 "modular_research.py"):
        value["sources"][name]=sha256((root/name).read_bytes()).hexdigest()
    if cfg.backend=="native":
        p=Path(accelerated._native.__file__)
        value["sources"]["native-binary"]=sha256(p.read_bytes()).hexdigest()
    return value


def digest(value):
    return sha256(canonical(value)).hexdigest()


def make_plan(cfg,generation,previous,champion):
    # Independent deterministic PRNG per generation eliminates saved RNG state.
    rng=Random(f"aethermind-fast-v1:{cfg.seed}:{generation}")
    if generation==0:
        return [(create(rng,cfg.profile),[],"genesis") for _ in range(cfg.population)]
    ranked=sorted(previous,key=lambda r:(r[1]["mean"],r[2]),reverse=True)
    elite=ranked[:max(2,cfg.population//4)]
    pool=list({r[2]:r for r in ranked}.values())
    plan=[(champion[0],[champion[2]],"elite")]
    while len(plan)<cfg.population:
        if rng.random()<.05:
            plan.append((create(rng,cfg.profile),[],"immigrant"))
            continue
        parent=lexicase(pool,rng) if cfg.selection=="lexicase" else rng.choice(elite)
        donor=rng.choice(pool) if rng.random()<.15 else None
        child=vary(parent[0],rng,cfg.profile,donor[0] if donor else None)
        plan.append((child,[parent[2]]+([donor[2]] if donor else []),
                     "fusion" if donor else "mutation"))
    return plan


def _evaluate_job(job):
    record, suite, backend=job
    return accelerated.evaluate(FlexibleGenome.from_record(record),suite,backend)


class Ledger:
    def __init__(self,path,cfg,*,create=True):
        self.db=(sqlite3.connect(path,timeout=10) if create else
                 sqlite3.connect(Path(path).resolve().as_uri()+"?mode=ro",uri=True,timeout=10))
        try:
            self.db.execute("PRAGMA foreign_keys=ON")
            if create:
                self.db.execute("PRAGMA journal_mode=WAL")
                self.db.execute("PRAGMA synchronous=FULL")
            with self.db:
                if create:
                    self.db.execute("CREATE TABLE IF NOT EXISTS meta (id INTEGER PRIMARY KEY CHECK(id=1), body BLOB NOT NULL)")
                    self.db.execute("CREATE TABLE IF NOT EXISTS genomes (id TEXT PRIMARY KEY, body BLOB NOT NULL)")
                    self.db.execute("""CREATE TABLE IF NOT EXISTS candidates (
                    seq INTEGER PRIMARY KEY, genome TEXT NOT NULL REFERENCES genomes(id),
                    body BLOB NOT NULL, digest TEXT NOT NULL)""")
                expected=canonical({"schema":SCHEMA,"config":asdict(cfg),"runtime":identity(cfg)})
                found=self.db.execute("SELECT body FROM meta WHERE id=1").fetchone()
                if found is None:
                    if not create:
                        raise ValueError("missing research metadata")
                    self.db.execute("INSERT INTO meta VALUES (1,?)",(expected,))
                elif found[0]!=expected:
                    raise ValueError("database configuration or runtime mismatch")
        except BaseException:
            self.db.close()
            raise

    def close(self):
        self.db.close()

    def count(self):
        return self.db.execute("SELECT count(*) FROM candidates").fetchone()[0]

    def rows(self,start,end):
        return self.db.execute("""SELECT c.seq,c.genome,c.body,c.digest,g.body
                 FROM candidates c JOIN genomes g ON g.id=c.genome
                 WHERE c.seq>=? AND c.seq<? ORDER BY c.seq""",(start,end)).fetchall()

    def append(self,seq,genome,parents,operator,metrics,previous):
        identity=genome.identity
        body={"seq":seq,"id":identity,"parents":parents,"operator":operator,
              "metrics":metrics,"previous":previous}
        checksum=digest(body)
        with self.db:
            # One writer is supported; competing writers fail rather than overwrite.
            tail=self.db.execute("SELECT seq,digest FROM candidates ORDER BY seq DESC LIMIT 1").fetchone()
            expected=(seq-1,previous) if seq else None
            if tail!=expected:
                raise ValueError("ledger changed concurrently")
            record=canonical(genome.record())
            self.db.execute("INSERT OR IGNORE INTO genomes VALUES (?,?)",(identity,record))
            if self.db.execute("SELECT body FROM genomes WHERE id=?",(identity,)).fetchone()[0]!=record:
                raise ValueError("genome record collision")
            self.db.execute("INSERT INTO candidates VALUES (?,?,?,?)",(seq,identity,canonical(body),checksum))
        return checksum


def read_config(path):
    if not Path(path).is_file():
        raise ValueError("database does not exist")
    with closing(sqlite3.connect(path)) as db:
        row=db.execute("SELECT body FROM meta WHERE id=1").fetchone()
        if row is None:
            raise ValueError("missing metadata")
        return SearchConfig(**json.loads(row[0])["config"])


def run(path,cfg,*,workers=1,stop_after=None,verify_only=False):
    if type(workers) is not int or not 1<=workers<=32:
        raise ValueError("workers outside bounds")
    if verify_only and not Path(path).is_file():
        raise ValueError("database does not exist")
    limit=cfg.population*cfg.generations
    if not verify_only and stop_after is not None and (type(stop_after) is not int or not 1<=stop_after<=limit):
        raise ValueError("invalid candidate stop boundary")
    train=advanced_episodes(cfg.seed*2,cfg.episode_count,cfg.length)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with closing(Ledger(path,cfg,create=not verify_only)) as ledger:
        saved=ledger.count()
        if saved>limit or (stop_after is not None and stop_after<saved):
            raise ValueError("invalid saved candidate count or stop boundary")
        target=saved if verify_only else (stop_after or limit)
        # Reconstruct generation plans from committed results, not from mutable RNG state.
        champion=None; previous=[]; checksum=ZERO
        pool=ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context("spawn")) if workers>1 else nullcontext(None)
        with pool as executor:
            for generation in range(cfg.generations):
                start=generation*cfg.population
                if start>=target:
                    break
                plan=make_plan(cfg,generation,previous,champion)
                old=ledger.rows(start,min(start+cfg.population,saved))
                current=[]
                for seq, gid, raw, hashed, genome_raw in old:
                    expected=start+len(current)
                    genome, parents, op=plan[len(current)]
                    body=json.loads(raw)
                    if (seq!=expected or gid!=genome.identity or genome_raw!=canonical(genome.record())
                            or body["seq"]!=seq or body["id"]!=gid or body["parents"]!=parents
                            or body["operator"]!=op or body["previous"]!=checksum or digest(body)!=hashed):
                        raise ValueError("ledger plan or checksum mismatch")
                    metrics=body["metrics"]
                    if verify_only and metrics!=accelerated.evaluate(genome,train,cfg.backend):
                        raise ValueError("candidate replay mismatch")
                    checksum=hashed
                    current.append((genome,metrics,gid))
                if len(old)!=max(0,min(cfg.population,saved-start)):
                    raise ValueError("missing candidate record")
                count=min(cfg.population,target-start)
                pending=plan[len(current):count]
                jobs=((g.record(),train,cfg.backend) for g,_,_ in pending)
                values=map(_evaluate_job,jobs) if executor is None else executor.map(_evaluate_job,jobs,chunksize=1)
                for (genome,parents,op),metrics in zip(pending,values,strict=True):
                    seq=start+len(current)
                    checksum=ledger.append(seq,genome,parents,op,metrics,checksum)
                    current.append((genome,metrics,genome.identity))
                for row in current:
                    if champion is None or (row[1]["mean"],row[2])>(champion[1]["mean"],champion[2]):
                        champion=row
                previous=current
        if ledger.count()!=target:
            raise ValueError("ledger count mismatch")
        result={"status":"complete" if target==limit else "paused","candidates":target,
                "chain":checksum,"config":asdict(cfg)}
        if target==limit:
            g,m,i=champion
            result.update(champion_id=i,champion=g.record(),train=m,
                          holdout=accelerated.evaluate(g,advanced_episodes(cfg.seed*2+1,cfg.episode_count*2,cfg.length),cfg.backend))
        return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="command",required=True)
    start=commands.add_parser("run");start.add_argument("database")
    for name,default in (("seed",1000),("population",48),("generations",40),("episode-count",4),("length",24)):
        start.add_argument("--"+name,type=int,default=default)
    start.add_argument("--profile",choices=("flat","modular","flexible"),default="flexible")
    start.add_argument("--backend",choices=("python","native"),default="python")
    start.add_argument("--selection",choices=("lexicase","elite"),default="lexicase")
    resume=commands.add_parser("resume");resume.add_argument("database")
    check=commands.add_parser("verify");check.add_argument("database")
    for cmd in (start,resume):
        cmd.add_argument("--workers",type=int,default=1)
        cmd.add_argument("--stop-after",type=int)
    args=parser.parse_args()
    cfg=(SearchConfig(args.seed,args.population,args.generations,args.episode_count,args.length,
                      args.profile,args.backend,args.selection) if args.command=="run" else read_config(args.database))
    result=run(args.database,cfg,workers=getattr(args,"workers",1),
               stop_after=getattr(args,"stop_after",None),verify_only=args.command=="verify")
    if args.command=="verify":
        result["replay"]="verified"
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
