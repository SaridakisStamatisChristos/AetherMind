"""G4: factorial tests of task-wise selection and less destructive variation."""
import argparse
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean, median
from .advanced import TASKS, advanced_episodes
from .genome import ADVANCED_OPS, Gene, Genome
from .modular import create, vary
from .modular_research import ResearchConfig, evaluate, search as original_search, modular_runtime
from .persistence import publish, read_bundle

METHODS = ("baseline", "lexicase", "local_variation", "combined")


@dataclass(frozen=True)
class ExplorationConfig(ResearchConfig):
    seeds: tuple = tuple(range(500, 508))
    generations: int = 18


def lexicase(rows, rng):
    """Epsilon lexicase on four training-task scores, higher is better.

    MAD tolerances are calculated once on the original pool, not recalculated
    after filtering; randomly order tasks for every parent selection.
    Rows are (genome, metrics, identity).
    """
    if not rows:
        raise ValueError("empty parent pool")
    order = list(TASKS)
    rng.shuffle(order)
    tolerances = {}
    for task in TASKS:
        values = [r[1]["tasks"][task] for r in rows]
        center = median(values)
        tolerances[task] = median(abs(v - center) for v in values)
    survivors = list(rows)
    for task in order:
        best = max(r[1]["tasks"][task] for r in survivors)
        survivors = [r for r in survivors
                     if r[1]["tasks"][task] >= best - tolerances[task]]
        if len(survivors) == 1:
            break
    return rng.choice(survivors)


def local_edit(parent, rng, scale=.15):
    """One gene field at a time; no target, task or solver-specific changes."""
    i = rng.randrange(len(parent.modules))
    modules = list(parent.modules)
    graph = modules[i]
    nodes = list(graph.nodes)
    j = rng.randrange(len(nodes))
    g = nodes[j]
    field = rng.randrange(6)
    if field == 0:
        g = replace(g, op=rng.choice(ADVANCED_OPS))
    elif field < 3:
        g = replace(g, **{("a", "b")[field - 1]: rng.randrange(len(nodes) + 2)})
    else:
        name = ("wa", "wb", "bias")[field - 3]
        value = max(-4., min(4., getattr(g, name) + rng.gauss(0, scale)))
        g = replace(g, **{name: value})
    nodes[j] = g
    modules[i] = Genome(tuple(nodes), graph.outputs)
    return replace(parent, modules=tuple(modules))


def key(row):
    return row[1]["mean"], row[2]


def search(cfg, seed, method):
    if method not in METHODS:
        raise ValueError("unknown exploration method")
    if method == "baseline":
        return original_search(cfg, seed, "modular")
    use_lexicase = method in ("lexicase", "combined")
    use_local = method in ("local_variation", "combined")
    rng = Random(seed)
    train = advanced_episodes(seed * 2, cfg.episode_count, cfg.length)
    population = [(create(rng), (), "genesis") for _ in range(cfg.population)]
    champion, specialists, archive = None, {}, {}
    history, lineage = [], []
    stagnation = 0
    for generation in range(cfg.generations):
        ranked = []
        for g, parents, operator in population:
            metrics = evaluate(g, train, "modular")
            identity = g.identity
            row = (g, metrics, identity)
            ranked.append(row)
            lineage.append({"generation": generation, "id": identity, "parents": list(parents),
                            "operator": operator, "genome": g.record(), "metrics": metrics})
            cell = tuple(min(9, int(metrics["tasks"][t] * 10)) for t in TASKS)
            if cell not in archive or key(row) > key(archive[cell]):
                archive[cell] = row
            for t in TASKS:
                if t not in specialists or (metrics["tasks"][t], *key(row)) > (
                        specialists[t][1]["tasks"][t], *key(specialists[t])):
                    specialists[t] = row
        ranked.sort(key=key, reverse=True)
        improved = champion is None or ranked[0][1]["mean"] > champion[1]["mean"]
        stagnation = 0 if improved else stagnation + 1
        if champion is None or key(ranked[0]) > key(champion):
            champion = ranked[0]
        weakest = min(TASKS, key=lambda t: champion[1]["tasks"][t])
        history.append({"generation": generation, "best_ever": champion[1]["mean"],
                        "champion_tasks": dict(champion[1]["tasks"]),
                        "stagnation": stagnation, "archive_cells": len(archive),
                        "unique_population": len({r[2] for r in ranked})})
        if generation + 1 == cfg.generations:
            break
        elite = ranked[:max(2, cfg.population // 4)]
        pool = sorted(archive.values(), key=key)
        population = [(champion[0], (champion[2],), "elite")]
        while len(population) < cfg.population:
            # Immigrants count against exactly the same evaluation budget.
            if use_local and rng.random() < (.20 if stagnation >= 4 else .05):
                population.append((create(rng), (), "immigrant"))
                continue
            if use_lexicase:
                # Deduplicate so repeated elites do not distort MAD or sampling.
                candidates = {r[2]: r for r in (*ranked, *pool)}
                parent = lexicase(list(candidates.values()), rng)
            else:
                r = rng.random()
                if r < .25:
                    parent = specialists[weakest]
                elif r < .50:
                    parent = rng.choice(pool)
                else:
                    parent = rng.choice(elite)
            donor = rng.choice(pool) if rng.random() < .15 else None
            if donor is not None:
                child = vary(parent[0], rng, donor[0])
                parents, operator = (parent[2], donor[2]), "fusion"
            elif use_local and rng.random() < .60:
                child = local_edit(parent[0], rng, .35 if stagnation >= 4 else .15)
                parents, operator = (parent[2],), "local"
            else:
                child = vary(parent[0], rng)
                parents, operator = (parent[2],), "original"
            population.append((child, parents, operator))
    g, training, identity = champion
    holdout = advanced_episodes(seed * 2 + 1, cfg.episode_count * 2, cfg.length)
    return {"champion_id": identity, "champion": g.record(), "train": training,
            "holdout": evaluate(g, holdout, "modular"), "history": history, "lineage": lineage,
            "candidate_evaluations": len(lineage),
            "training_node_steps": sum(r["metrics"]["node_steps"] for r in lineage),
            "training_memory_slot_updates": sum(r["metrics"]["memory_slot_updates"] for r in lineage)}


def experiment(cfg, *, executor=None):
    execute = search if executor is None else executor
    rows = []
    for seed in cfg.seeds:
        methods = {m: execute(cfg, seed, m) for m in METHODS}
        initial = [r["id"] for r in methods["baseline"]["lineage"][:cfg.population]]
        for result in methods.values():
            if result["candidate_evaluations"] != cfg.population * cfg.generations:
                raise ValueError("unequal candidate budget")
            if [r["id"] for r in result["lineage"][:cfg.population]] != initial:
                raise ValueError("unequal initial population")
            winner = max(result["lineage"], key=lambda r: (r["metrics"]["mean"], r["id"]))
            if winner["id"] != result["champion_id"] or winner["metrics"] != result["train"]:
                raise ValueError("invalid training champion")
        rows.append({"seed": seed, "methods": methods})
    summary = {}
    for method in METHODS:
        records = [r["methods"][method] for r in rows]
        scores = [r["holdout"]["mean"] for r in records]
        summary[method] = {"mean": mean(scores), "min": min(scores), "max": max(scores),
                           "accuracy": mean(r["holdout"]["accuracy"] for r in records),
                           "brier": mean(r["holdout"]["brier"] for r in records),
                           "mean_train": mean(r["train"]["mean"] for r in records),
                           "task_means": {t: mean(r["holdout"]["tasks"][t] for r in records) for t in TASKS},
                           "mean_training_node_steps": mean(r["training_node_steps"] for r in records),
                           "mean_training_memory_slot_updates": mean(r["training_memory_slot_updates"] for r in records),
                           "mean_unique_genomes": mean(len({x["id"] for x in r["lineage"]}) for r in records),
                           "wins_over_zero": sum(s > .75 for s in scores)}
    comparisons = {}
    for method in METHODS[1:]:
        d = [r["methods"][method]["holdout"]["mean"] - r["methods"]["baseline"]["holdout"]["mean"]
             for r in rows]
        comparisons[method] = {"mean_delta": mean(d), "wins": sum(x > 0 for x in d),
                               "losses": sum(x < 0 for x in d), "ties": sum(x == 0 for x in d),
                               "paired_deltas": d}
    interactions = []
    for row in rows:
        s = {m: row["methods"][m]["holdout"]["mean"] for m in METHODS}
        interactions.append(s["combined"] - s["lexicase"] - s["local_variation"] + s["baseline"])
    return {"schema": 1, "config": {**asdict(cfg), "seeds": list(cfg.seeds)}, "status": "exploratory",
            "rows": rows, "summary": summary, "comparisons": comparisons,
            "factorial_interaction": {"mean": mean(interactions), "paired_values": interactions},
            "zero_reference": .75}


def runtime():
    identity = modular_runtime()
    identity["sources"]["exploration.py"] = sha256(Path(__file__).read_bytes()).hexdigest()
    return identity


def verify(path):
    _, payload = read_bundle(path, "discovery")
    if payload.get("experiment") != "exploration-v1" or payload["runtime"] != runtime():
        raise ValueError("incompatible exploration bundle")
    if experiment(ExplorationConfig(**payload["result"]["config"])) != payload["result"]:
        raise ValueError("exploration replay mismatch")
    return {"integrity": "verified", "replay": "verified"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(500, 508)))
    parser.add_argument("--population", type=int, default=24)
    parser.add_argument("--generations", type=int, default=18)
    parser.add_argument("--episode-count", type=int, default=4)
    parser.add_argument("--length", type=int, default=24)
    parser.add_argument("--output", default="results/exploration.json")
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(args.verify), indent=2))
        return
    cfg = ExplorationConfig(args.seeds, args.population, args.generations, args.episode_count, args.length)
    result = experiment(cfg)
    publish(args.output, "discovery", {"runtime": runtime(), "experiment": "exploration-v1",
                                       "result": result})
    print(json.dumps({k: result[k] for k in ("summary", "comparisons", "factorial_interaction")}, indent=2))


if __name__ == "__main__":
    main()
