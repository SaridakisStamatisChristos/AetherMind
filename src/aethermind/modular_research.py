"""Matched candidate-budget exploratory modular architecture experiments."""
import argparse
from dataclasses import asdict, dataclass
import json
from hashlib import sha256
from pathlib import Path
from random import Random
from statistics import mean
from .advanced import TASKS, advanced_episodes
from .evolution import Config, run
from .modular import ModularGenome, ModularMind, create, vary
from .genome import Genome
from .persistence import clone_json, publish, read_bundle, runtime_identity

METHODS = ("modular", "no_memory", "one_cycle", "uniform_focus", "flat")


@dataclass(frozen=True)
class ResearchConfig:
    seeds: tuple = tuple(range(300, 308))
    population: int = 24
    generations: int = 20
    episode_count: int = 4
    length: int = 24

    def __post_init__(self):
        if not isinstance(self.seeds, (tuple, list)):
            raise ValueError("seeds must be a sequence")
        object.__setattr__(self, "seeds", tuple(self.seeds))
        if (not 2 <= len(self.seeds) <= 32 or len(set(self.seeds)) != len(self.seeds)
                or any(type(s) is not int or s < 0 for s in self.seeds)):
            raise ValueError("require 2–32 distinct nonnegative seeds")
        Config(0, self.population, self.generations, self.episode_count, self.length,
               "advanced", objective="performance")
        if len(self.seeds) * self.population * self.generations * len(METHODS) > 100000:
            raise ValueError("research budget exceeds 100000 candidates")


def evaluate(genome, suite, method):
    m = ModularMind(genome, memory=method != "no_memory", single_cycle=method == "one_cycle")
    losses = {t: [] for t in TASKS}
    confidence, correctness = [], []
    node_steps = 0
    writes = 0
    for ep in suite:
        m.reset()
        for x, target in zip(ep.inputs, ep.targets, strict=True):
            y, c = m.step(x)
            node_steps += m.cycles * sum(len(g.nodes) for g in genome.modules)
            writes += 2 if m.memory_enabled else 0
            if target is not None:
                losses[ep.task].append((y - target) ** 2 / 4)
                correctness.append(float(abs(y - target) <= .5))
                confidence.append((c + 1) / 2)
    tasks = {t: 1 - mean(v) for t, v in losses.items()}
    return {"tasks": tasks, "mean": mean(tasks.values()), "accuracy": mean(correctness),
            "brier": mean((p - y)**2 for p, y in zip(confidence, correctness, strict=True)),
            "node_steps": node_steps, "memory_slot_updates": writes}


def _key(row):
    return row[1]["mean"], row[0].identity


def search(cfg, seed, method):
    if method not in METHODS[:-1]:
        raise ValueError("invalid modular search method")
    rng = Random(seed)
    train = advanced_episodes(seed * 2, cfg.episode_count, cfg.length)
    population = [(create(rng), ()) for _ in range(cfg.population)]
    champion, specialists, archive = None, {}, {}
    history, lineage = [], []
    for generation in range(cfg.generations):
        ranked = []
        for g, parents in population:
            metrics = evaluate(g, train, method)
            row = (g, metrics)
            ranked.append(row)
            lineage.append({"generation": generation, "id": g.identity, "parents": list(parents),
                            "genome": g.record(), "metrics": metrics})
            # Preserve performance tradeoffs rather than only activity/mean.
            cell = tuple(min(9, int(metrics["tasks"][t] * 10)) for t in TASKS)
            if cell not in archive or _key(row) > _key(archive[cell]):
                archive[cell] = row
            for t in TASKS:
                if t not in specialists or (metrics["tasks"][t], *_key(row)) > (
                        specialists[t][1]["tasks"][t], *_key(specialists[t])):
                    specialists[t] = row
        ranked.sort(key=_key, reverse=True)
        if champion is None or _key(ranked[0]) > _key(champion):
            champion = ranked[0]
        # Adaptive curriculum selects a parent emphasis, not different data or
        # incomparable fitness values. Final selection always uses all tasks.
        weakest = min(TASKS, key=lambda t: champion[1]["tasks"][t])
        history.append({"generation": generation, "best_ever": champion[1]["mean"],
                        "champion_tasks": dict(champion[1]["tasks"]),
                        "focus": weakest if method != "uniform_focus" else None,
                        "archive_cells": len(archive)})
        if generation + 1 == cfg.generations:
            break
        elite = ranked[:max(2, cfg.population // 4)]
        pool = sorted(archive.values(), key=_key)
        population = [(champion[0], (champion[0].identity,))]
        while len(population) < cfg.population:
            r = rng.random()
            if r < .25:
                focus = rng.choice(TASKS) if method == "uniform_focus" else weakest
                parent = specialists[focus][0]
            elif r < .50:
                parent = rng.choice(pool)[0]
            else:
                parent = rng.choice(elite)[0]
            donor = rng.choice(pool)[0] if rng.random() < .15 else None
            child = vary(parent, rng, donor)
            parents = (parent.identity,) if donor is None else (parent.identity, donor.identity)
            population.append((child, parents))
    g, training = champion
    holdout = advanced_episodes(seed * 2 + 1, cfg.episode_count * 2, cfg.length)
    test = evaluate(g, holdout, method)
    return {"champion_id": g.identity, "champion": g.record(), "train": training,
            "holdout": test, "history": history, "lineage": lineage,
            "candidate_evaluations": len(lineage),
            "training_node_steps": sum(r["metrics"]["node_steps"] for r in lineage),
            "training_memory_slot_updates": sum(r["metrics"]["memory_slot_updates"] for r in lineage)}


def flat_search(cfg, seed):
    c = Config(seed, cfg.population, cfg.generations, cfg.episode_count,
               cfg.length, "advanced", objective="performance")
    r = run(c)
    return {**r, "candidate_evaluations": len(r["lineage"]),
            "training_node_steps": sum(row["metrics"]["nodes"] for row in r["lineage"])
                                   * len(TASKS) * cfg.episode_count * cfg.length,
            "training_memory_slot_updates": 0}


def config_record(cfg):
    return {**asdict(cfg), "seeds": list(cfg.seeds)}


def validate_completed(cfg, completed):
    """Check ordered prefix and structural provenance before resuming.
    Full numerical validation is performed by independent replay.
    """
    if not isinstance(completed, list) or len(completed) > len(cfg.seeds) * len(METHODS):
        raise ValueError("invalid completed-run count")
    for i, record in enumerate(completed):
        seed, method = cfg.seeds[i // len(METHODS)], METHODS[i % len(METHODS)]
        if (record["seed"], record["method"]) != (seed, method):
            raise ValueError("checkpoint run order mismatch")
        result = record["result"]
        budget = cfg.population * cfg.generations
        if result["candidate_evaluations"] != budget or len(result["lineage"]) != budget:
            raise ValueError("checkpoint candidate budget mismatch")
        seen = set()
        for generation in range(cfg.generations):
            cohort = result["lineage"][generation * cfg.population:(generation + 1) * cfg.population]
            for row in cohort:
                g = (Genome if method == "flat" else ModularGenome).from_record(row["genome"])
                if row["generation"] != generation or g.identity != row["id"] or not set(row["parents"]) <= seen:
                    raise ValueError("invalid checkpoint ancestry")
            seen.update(row["id"] for row in cohort)
        winner = max(result["lineage"], key=lambda r: (r["metrics"]["mean"], r["id"]))
        if (winner["id"] != result["champion_id"] or winner["genome"] != result["champion"]
                or winner["metrics"] != result["train"]):
            raise ValueError("checkpoint champion mismatch")


def experiment(cfg, *, snapshot=None, checkpoint=None, stop_after=None):
    """Resume at completed seed/method boundaries; no partial search is saved."""
    completed = []
    total = len(cfg.seeds) * len(METHODS)
    if snapshot is not None:
        if (snapshot["schema"] != 1 or snapshot["runtime"] != modular_runtime()
                or snapshot["experiment"] != "modular-checkpoint-v1"
                or snapshot["config"] != config_record(cfg)):
            raise ValueError("incompatible modular checkpoint")
        completed = clone_json(snapshot["completed"])
        validate_completed(cfg, completed)
    if stop_after is not None and (checkpoint is None or type(stop_after) is not int
                                   or not len(completed) < stop_after <= total):
        raise ValueError("stop_after requires a checkpoint and future run boundary")
    for i in range(len(completed), total):
        seed, method = cfg.seeds[i // len(METHODS)], METHODS[i % len(METHODS)]
        result = flat_search(cfg, seed) if method == "flat" else search(cfg, seed, method)
        completed.append({"seed": seed, "method": method, "result": result})
        if checkpoint is not None:
            checkpoint(clone_json({"schema": 1, "runtime": modular_runtime(),
                                   "experiment": "modular-checkpoint-v1",
                                   "config": config_record(cfg), "completed": completed}))
        if stop_after == i + 1 and stop_after < total:
            return None
    rows = []
    for i, seed in enumerate(cfg.seeds):
        group = completed[i * len(METHODS):(i + 1) * len(METHODS)]
        methods = {r["method"]: r["result"] for r in group}
        initial = [r["id"] for r in methods["modular"]["lineage"][:cfg.population]]
        for m in METHODS:
            if methods[m]["candidate_evaluations"] != cfg.population * cfg.generations:
                raise ValueError("unequal candidate budget")
            if m != "flat" and [r["id"] for r in methods[m]["lineage"][:cfg.population]] != initial:
                raise ValueError("unequal modular initialization")
        rows.append({"seed": seed, "methods": methods})
    summary = {}
    for m in METHODS:
        records = [r["methods"][m] for r in rows]
        scores = [r["holdout"]["mean"] for r in records]
        summary[m] = {"mean": mean(scores), "min": min(scores), "max": max(scores),
                      "accuracy": mean(r["holdout"]["accuracy"] for r in records),
                      "brier": mean(r["holdout"]["brier"] for r in records),
                      "mean_train": mean(r["train"]["mean"] for r in records),
                      "mean_training_node_steps": mean(r["training_node_steps"] for r in records),
                      "mean_training_memory_slot_updates": mean(r["training_memory_slot_updates"] for r in records),
                      "task_means": {t: mean(r["holdout"]["tasks"][t] for r in records) for t in TASKS},
                      "wins_over_zero": sum(s > .75 for s in scores)}
    comparisons = {}
    for m in METHODS[1:]:
        d = [r["methods"]["modular"]["holdout"]["mean"] -
             r["methods"][m]["holdout"]["mean"] for r in rows]
        comparisons[m] = {"mean_delta": mean(d), "wins": sum(x > 0 for x in d),
                          "losses": sum(x < 0 for x in d), "ties": sum(x == 0 for x in d),
                          "paired_deltas": d}
    return {"schema": 1, "config": config_record(cfg),
            "status": "exploratory", "rows": rows, "summary": summary,
            "comparisons": comparisons, "zero_reference": .75}


def modular_runtime():
    root = Path(__file__).parent
    runtime = runtime_identity()
    runtime["sources"].update({name: sha256((root / name).read_bytes()).hexdigest()
                               for name in ("modular.py", "modular_research.py")})
    return runtime


def bundle(result):
    return {"runtime": modular_runtime(), "experiment": "modular-v1", "result": result}


def verify(path, *, replay=False):
    kind, payload = read_bundle(path)
    if kind == "checkpoint" and payload.get("experiment") == "modular-checkpoint-v1":
        if replay:
            if payload["runtime"] != modular_runtime():
                raise ValueError("incompatible runtime")
            cfg = ResearchConfig(**payload["config"])
            validate_completed(cfg, payload["completed"])
            boundary = len(payload["completed"])
            if not boundary:
                raise ValueError("empty checkpoint")
            last = []
            experiment(cfg, checkpoint=lambda s: last.__setitem__(slice(None), [s]),
                       stop_after=boundary)
            if last[0] != payload:
                raise ValueError("modular checkpoint replay mismatch")
        return {"integrity": "verified", "replay": "verified" if replay else "not run"}
    if kind != "discovery" or payload.get("experiment") != "modular-v1":
        raise ValueError("not a modular research bundle")
    if replay:
        if payload["runtime"] != modular_runtime():
            raise ValueError("incompatible runtime")
        result = experiment(ResearchConfig(**payload["result"]["config"]))
        if result != payload["result"]:
            raise ValueError("modular replay mismatch")
    return {"integrity": "verified", "replay": "verified" if replay else "not run"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", help="verify and replay a modular research bundle")
    parser.add_argument("--checkpoint", help="save after each completed method")
    parser.add_argument("--resume", help="resume a saved modular checkpoint")
    parser.add_argument("--stop-after", type=int, help="absolute completed-method count")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(300, 308)))
    parser.add_argument("--population", type=int, default=24)
    parser.add_argument("--generations", type=int, default=20)
    parser.add_argument("--episode-count", type=int, default=4)
    parser.add_argument("--length", type=int, default=24)
    parser.add_argument("--output", default="results/modular.json")
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(args.verify, replay=True), indent=2))
        return
    snapshot = None
    if args.resume:
        _, snapshot = read_bundle(args.resume, "checkpoint")
        cfg = ResearchConfig(**snapshot["config"])
        if Path(args.resume).resolve() == Path(args.output).resolve():
            parser.error("resume source and output must differ")
    else:
        cfg = ResearchConfig(args.seeds, args.population, args.generations, args.episode_count, args.length)
    checkpoint = args.checkpoint or args.resume
    if checkpoint and Path(checkpoint).resolve() == Path(args.output).resolve():
        parser.error("checkpoint and output must differ")
    result = experiment(cfg, snapshot=snapshot,
                        checkpoint=(lambda s: publish(checkpoint, "checkpoint", s)) if checkpoint else None,
                        stop_after=args.stop_after)
    if result is None:
        print(json.dumps({"status": "paused", "checkpoint": checkpoint}))
        return
    publish(args.output, "discovery", bundle(result))
    print(json.dumps({"summary": result["summary"], "comparisons": result["comparisons"]}, indent=2))


if __name__ == "__main__":
    main()
