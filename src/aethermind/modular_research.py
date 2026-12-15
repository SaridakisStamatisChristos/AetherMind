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
from .modular import ModularMind, create, vary
from .persistence import publish, read_bundle, runtime_identity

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


def experiment(cfg):
    rows = []
    for seed in cfg.seeds:
        methods = {m: search(cfg, seed, m) for m in METHODS[:-1]}
        methods["flat"] = flat_search(cfg, seed)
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
    return {"schema": 1, "config": {**asdict(cfg), "seeds": list(cfg.seeds)},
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
    _, payload = read_bundle(path, "discovery")
    if payload.get("experiment") != "modular-v1":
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
    cfg = ResearchConfig(args.seeds, args.population, args.generations, args.episode_count, args.length)
    result = experiment(cfg)
    publish(args.output, "discovery", bundle(result))
    print(json.dumps({"summary": result["summary"], "comparisons": result["comparisons"]}, indent=2))


if __name__ == "__main__":
    main()
