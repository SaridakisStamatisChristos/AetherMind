"""G3: staged environments, isolated from the G1/G2 research engine."""
import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean
from .advanced import TASKS, Probe, advanced_episodes
from .modular import create, vary
from .modular_research import ResearchConfig, evaluate, _key, modular_runtime
from .persistence import publish, read_bundle

METHODS = ("adaptive", "scheduled", "static")


@dataclass(frozen=True)
class CurriculumConfig(ResearchConfig):
    seeds: tuple = tuple(range(400, 408))
    generations: int = 18
    mastery: float = .80

    def __post_init__(self):
        super().__post_init__()
        if self.generations < 3 or not .75 < self.mastery <= 1:
            raise ValueError("require >=3 generations and mastery in (.75,1]")


def scheduled_level(generation, generations):
    return min(2, 3 * generation // generations)


def curriculum_episodes(seed, count, length, level):
    if type(level) is not int or level not in (0, 1, 2):
        raise ValueError("invalid curriculum level")
    if level == 2:
        return advanced_episodes(seed, count, length)
    write_rate = (.45, .35)[level]
    query_rate = (.75, .55)[level]
    context_rate = (.12, .20)[level]
    noise = (.0, .5)[level]
    reliability = (.95, .85)[level]
    if count < 1 or length < 4:
        raise ValueError("invalid probe dimensions")
    rng = Random(seed)
    result = []
    for index, task in enumerate(TASKS):
        for _ in range(count):
            xs, ys = [(0., (-.75, -.25, .25, .75)[index])], [None]
            latent = rng.choice((-1, 1))
            age = 0
            for t in range(1, length):
                a = rng.choice((-1, 1))
                if task == "cue_recall":
                    if t == 1 or (t < length - 1 and rng.random() < write_rate):
                        latent = a
                        x, y = (a, 1), None
                    elif t == length - 1 or rng.random() < query_rate:
                        x, y = (a if rng.random() < noise else 0, -1), latent
                    else:
                        x, y = (a if rng.random() < noise else 0, 0), None
                elif task == "context_switch":
                    if t == 1 or (t < length - 1 and rng.random() < context_rate):
                        latent = a
                        x, y = (0, a), None
                    else:
                        x, y = (a, 0), latent * a
                elif task == "interval":
                    if t == 1 or (t < length - 1 and rng.random() < .22):
                        age = 0
                        x, y = (1, 0), None
                    else:
                        age += 1
                        x, y = (0, a if rng.random() < noise else 0), 1 if age >= 3 else -1
                else:
                    if t == 1 or rng.random() < .15:
                        latent = rng.choice((-1, 1))
                    observation = latent if rng.random() < reliability else -latent
                    x, y = (observation, 0), latent
                xs.append(x)
                ys.append(y)
            result.append(Probe(task, tuple(xs), tuple(ys)))
    return tuple(result)



def search(cfg, seed, method):
    if method not in METHODS:
        raise ValueError("invalid modular search method")
    rng = Random(seed)
    suites = tuple(curriculum_episodes(seed * 2, cfg.episode_count, cfg.length, level)
                   for level in range(3))
    level = -1
    promotions = []
    population = [(create(rng), ()) for _ in range(cfg.population)]
    champion, specialists, archive = None, {}, {}
    history, lineage = [], []
    for generation in range(cfg.generations):
        scheduled = scheduled_level(generation, cfg.generations)
        next_level = 2 if method == "static" else scheduled
        if method == "adaptive" and level >= 0:
            mastered = min(champion[1]["tasks"].values()) >= cfg.mastery
            next_level = max(scheduled, min(2, level + int(mastered)))
        if next_level != level:
            # Scores from distinct environments must never compete.
            level = next_level
            champion, specialists, archive = None, {}, {}
            promotions.append({"generation": generation, "level": level})
        train = suites[level]
        ranked = []
        for g, parents in population:
            metrics = evaluate(g, train, "modular")
            row = (g, metrics)
            ranked.append(row)
            lineage.append({"generation": generation, "level": level, "id": g.identity, "parents": list(parents),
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
        history.append({"generation": generation, "level": level, "stage_best": champion[1]["mean"],
                        "champion_tasks": dict(champion[1]["tasks"]),
                        "focus": weakest,
                        "archive_cells": len(archive)})
        if generation + 1 == cfg.generations:
            break
        elite = ranked[:max(2, cfg.population // 4)]
        pool = sorted(archive.values(), key=_key)
        population = [(champion[0], (champion[0].identity,))]
        while len(population) < cfg.population:
            r = rng.random()
            if r < .25:
                focus = weakest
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
    test = evaluate(g, holdout, "modular")
    return {"champion_id": g.identity, "champion": g.record(), "train": training,
            "holdout": test, "history": history, "lineage": lineage, "promotions": promotions,
            "candidate_evaluations": len(lineage),
            "training_node_steps": sum(r["metrics"]["node_steps"] for r in lineage),
            "training_memory_slot_updates": sum(r["metrics"]["memory_slot_updates"] for r in lineage)}



def experiment(cfg, *, executor=None):
    execute = search if executor is None else executor
    rows = []
    for seed in cfg.seeds:
        methods = {m: execute(cfg, seed, m) for m in METHODS}
        common = [r["id"] for r in methods["static"]["lineage"][:cfg.population]]
        for result in methods.values():
            if result["candidate_evaluations"] != cfg.population * cfg.generations:
                raise ValueError("unequal candidate budget")
            if [r["id"] for r in result["lineage"][:cfg.population]] != common:
                raise ValueError("initial population mismatch")
            hard = [r for r in result["lineage"] if r["level"] == 2]
            winner = max(hard, key=lambda r: (r["metrics"]["mean"], r["id"]))
            if winner["id"] != result["champion_id"] or winner["metrics"] != result["train"]:
                raise ValueError("champion not selected on full difficulty")
        rows.append({"seed": seed, "methods": methods})
    summary = {}
    for method in METHODS:
        records = [r["methods"][method] for r in rows]
        scores = [r["holdout"]["mean"] for r in records]
        summary[method] = {"mean": mean(scores), "min": min(scores), "max": max(scores),
                           "accuracy": mean(r["holdout"]["accuracy"] for r in records),
                           "task_means": {t: mean(r["holdout"]["tasks"][t] for r in records) for t in TASKS},
                           "mean_train": mean(r["train"]["mean"] for r in records),
                           "mean_training_node_steps": mean(r["training_node_steps"] for r in records),
                           "mean_training_memory_slot_updates": mean(r["training_memory_slot_updates"] for r in records),
                           "mean_full_difficulty_evaluations": mean(sum(x["level"] == 2 for x in r["lineage"]) for r in records),
                           "wins_over_zero": sum(s > .75 for s in scores),
                           "promotions": [r["promotions"] for r in records]}
    comparisons = {}
    for method in METHODS[:-1]:
        d = [r["methods"][method]["holdout"]["mean"] - r["methods"]["static"]["holdout"]["mean"]
             for r in rows]
        comparisons[method] = {"mean_delta": mean(d), "wins": sum(x > 0 for x in d),
                               "losses": sum(x < 0 for x in d), "ties": sum(x == 0 for x in d),
                               "paired_deltas": d}
    return {"schema": 1, "config": {**asdict(cfg), "seeds": list(cfg.seeds)},
            "status": "exploratory", "rows": rows, "summary": summary, "comparisons": comparisons,
            "zero_reference": .75}


def runtime():
    identity = modular_runtime()
    identity["sources"]["curriculum.py"] = sha256(Path(__file__).read_bytes()).hexdigest()
    return identity


def verify(path):
    _, payload = read_bundle(path, "discovery")
    if payload.get("experiment") != "curriculum-v1" or payload["runtime"] != runtime():
        raise ValueError("incompatible curriculum bundle")
    if experiment(CurriculumConfig(**payload["result"]["config"])) != payload["result"]:
        raise ValueError("curriculum replay mismatch")
    return {"integrity": "verified", "replay": "verified"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(400, 408)))
    parser.add_argument("--population", type=int, default=24)
    parser.add_argument("--generations", type=int, default=18)
    parser.add_argument("--episode-count", type=int, default=4)
    parser.add_argument("--length", type=int, default=24)
    parser.add_argument("--mastery", type=float, default=.80)
    parser.add_argument("--output", default="results/curriculum.json")
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(args.verify), indent=2))
        return
    config = CurriculumConfig(args.seeds, args.population, args.generations,
                              args.episode_count, args.length, args.mastery)
    result = experiment(config)
    publish(args.output, "discovery", {"runtime": runtime(), "experiment": "curriculum-v1", "result": result})
    print(json.dumps({"summary": result["summary"], "comparisons": result["comparisons"]}, indent=2))


if __name__ == "__main__":
    main()
