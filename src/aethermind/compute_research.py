"""G5: hard resource ceilings for comparable architecture search.

The budget is deterministic graph node updates plus external memory slot
updates, not FLOPs, elapsed time, or full machine cost.
"""
import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean, median
from .advanced import TASKS, advanced_episodes, advanced_evaluate
from .evolution import Config
from .exploration import lexicase, local_edit, runtime as exploration_runtime
from .genome import ADVANCED_OPS, MAX_NODES, genesis, mutate, recombine
from .modular import MODULES, SLOTS, create, vary
from .modular_research import evaluate
from .persistence import publish, read_bundle

METHODS = ("flat_random", "flat_evolution", "modular_random",
           "modular_evolution", "modular_combined")
MAX_UNITS_PER_STEP = MODULES * MAX_NODES * 3 + SLOTS


@dataclass(frozen=True)
class ComputeConfig:
    seeds: tuple = tuple(range(800, 808))
    population: int = 24
    episode_count: int = 4
    length: int = 24
    budget: int = 4096  # units per complete sensory suite step count

    def __post_init__(self):
        if not isinstance(self.seeds, (list, tuple)):
            raise ValueError("seeds must be a sequence")
        object.__setattr__(self, "seeds", tuple(self.seeds))
        if (not 2 <= len(self.seeds) <= 32
                or any(type(s) is not int or s < 0 for s in self.seeds)
                or len(set(self.seeds)) != len(self.seeds)):
            raise ValueError("require 2–32 unique nonnegative seeds")
        Config(0, self.population, 1, self.episode_count, self.length,
               "advanced", objective="performance")
        # Initial modular candidates have 8 nodes, at most 3 cycles and 2 slots.
        if type(self.budget) is not int or not 26 * self.population <= self.budget <= 20000:
            raise ValueError("budget must cover initial population and be <=20000")

    @property
    def sensory_steps(self):
        return len(TASKS) * self.episode_count * self.length

    @property
    def compute_cap(self):
        return self.budget * self.sensory_steps


def resource_cost(genome, modular, steps):
    """Exact runtime counters, predicted from genome and suite dimensions."""
    if modular:
        return (steps * genome.cycles * sum(len(g.nodes) for g in genome.modules),
                steps * SLOTS)
    return steps * len(genome.nodes), 0


def measure(genome, suite, modular):
    steps = sum(len(ep.inputs) for ep in suite)
    nodes, slots = resource_cost(genome, modular, steps)
    if modular:
        result = evaluate(genome, suite, "modular")
        if (result["node_steps"], result["memory_slot_updates"]) != (nodes, slots):
            raise ValueError("runtime resource counters disagree")
        return result
    return {**advanced_evaluate(genome, suite), "node_steps": nodes,
            "memory_slot_updates": slots}


def key(row):
    return row[1]["mean"], row[2]


def sample(rng, modular):
    return create(rng) if modular else genesis(rng, ops=ADVANCED_OPS)


def search(cfg, seed, method):
    if method not in METHODS:
        raise ValueError("unknown compute method")
    modular = method.startswith("modular")
    random_only = method.endswith("random")
    combined = method == "modular_combined"
    rng = Random(seed)
    train = advanced_episodes(seed * 2, cfg.episode_count, cfg.length)
    initial = [sample(rng, modular) for _ in range(cfg.population)]
    lineage, recent, archive, specialists = [], [], {}, {}
    champion = None
    spent, node_steps, memory_updates, stagnation = 0, 0, 0, 0
    while True:
        index = len(lineage)
        if index < len(initial):
            genome, parents, operator = initial[index], (), "genesis"
        elif random_only or (combined and rng.random() < (.20 if stagnation >= 4 * cfg.population else .05)):
            genome, parents, operator = sample(rng, modular), (), "immigrant"
        else:
            pool = sorted(archive.values(), key=key)
            ranked = sorted(recent, key=key, reverse=True)
            elite = ranked[:max(2, cfg.population // 4)]
            if combined:
                candidates = {r[2]: r for r in (*ranked, *pool)}
                parent = lexicase(list(candidates.values()), rng)
            else:
                draw = rng.random()
                if draw < .25:
                    weakest = min(TASKS, key=lambda t: champion[1]["tasks"][t])
                    parent = specialists[weakest]
                elif draw < .50:
                    parent = rng.choice(pool)
                else:
                    parent = rng.choice(elite)
            donor = rng.choice(pool) if rng.random() < .15 else None
            if donor is not None:
                genome = (vary(parent[0], rng, donor[0]) if modular else
                          recombine(parent[0], donor[0], rng))
                parents, operator = (parent[2], donor[2]), "fusion"
            elif combined and rng.random() < .60:
                genome = local_edit(parent[0], rng, .35 if stagnation >= 4 * cfg.population else .15)
                parents, operator = (parent[2],), "local"
            else:
                genome = (vary(parent[0], rng) if modular else
                          mutate(parent[0], rng, "mixed", ops=ADVANCED_OPS))
                parents, operator = (parent[2],), "mutation"
        nodes, slots = resource_cost(genome, modular, cfg.sensory_steps)
        cost = nodes + slots
        if spent + cost > cfg.compute_cap:
            rejected = {"id": genome.identity, "genome": genome.record(),
                        "node_steps": nodes, "memory_slot_updates": slots, "cost": cost}
            break
        metrics = measure(genome, train, modular)
        if (metrics["node_steps"], metrics["memory_slot_updates"]) != (nodes, slots):
            raise ValueError("resource accounting mismatch")
        spent += cost
        node_steps += nodes
        memory_updates += slots
        identity = genome.identity
        row = (genome, metrics, identity)
        lineage.append({"index": index, "id": identity, "genome": genome.record(),
                        "parents": list(parents), "operator": operator, "metrics": metrics,
                        "cost": cost, "cumulative_cost": spent})
        recent.append(row)
        if len(recent) > cfg.population:
            recent.pop(0)
        cell = tuple(min(9, int(metrics["tasks"][t] * 10)) for t in TASKS)
        if cell not in archive or key(row) > key(archive[cell]):
            archive[cell] = row
        for t in TASKS:
            if t not in specialists or (metrics["tasks"][t], *key(row)) > (
                    specialists[t][1]["tasks"][t], *key(specialists[t])):
                specialists[t] = row
        improved = champion is None or metrics["mean"] > champion[1]["mean"]
        stagnation = 0 if improved else stagnation + 1
        if champion is None or key(row) > key(champion):
            champion = row
    genome, training, identity = champion
    holdout = advanced_episodes(seed * 2 + 1, cfg.episode_count * 2, cfg.length)
    return {"champion_id": identity, "champion": genome.record(), "train": training,
            "holdout": measure(genome, holdout, modular), "lineage": lineage,
            "candidate_evaluations": len(lineage), "compute_cap": cfg.compute_cap,
            "spent": spent, "unused": cfg.compute_cap - spent,
            "training_node_steps": node_steps, "training_memory_slot_updates": memory_updates,
            "first_unaffordable": rejected}


def experiment(cfg, *, executor=None):
    execute = search if executor is None else executor
    rows = []
    for seed in cfg.seeds:
        methods = {m: execute(cfg, seed, m) for m in METHODS}
        for method, result in methods.items():
            if not (result["spent"] <= cfg.compute_cap and
                    0 <= result["unused"] < result["first_unaffordable"]["cost"] <=
                    MAX_UNITS_PER_STEP * cfg.sensory_steps):
                raise ValueError("compute ceiling or residual violated")
            if result["spent"] != result["training_node_steps"] + result["training_memory_slot_updates"]:
                raise ValueError("compute ledger inconsistent")
            if result["candidate_evaluations"] < cfg.population:
                raise ValueError("incomplete initialization")
            reference = methods["modular_random" if method.startswith("modular") else "flat_random"]
            if [r["id"] for r in result["lineage"][:cfg.population]] != [
                    r["id"] for r in reference["lineage"][:cfg.population]]:
                raise ValueError("initial population mismatch")
            winner = max(result["lineage"], key=lambda r: (r["metrics"]["mean"], r["id"]))
            if winner["id"] != result["champion_id"] or winner["metrics"] != result["train"]:
                raise ValueError("invalid training champion")
        rows.append({"seed": seed, "methods": methods})
    summary = {}
    for method in METHODS:
        records = [row["methods"][method] for row in rows]
        scores = [r["holdout"]["mean"] for r in records]
        summary[method] = {"mean": mean(scores), "median": median(scores),
                           "min": min(scores), "max": max(scores),
                           "accuracy": mean(r["holdout"]["accuracy"] for r in records),
                           "brier": mean(r["holdout"]["brier"] for r in records),
                           "mean_train": mean(r["train"]["mean"] for r in records),
                           "task_means": {t: mean(r["holdout"]["tasks"][t] for r in records) for t in TASKS},
                           "mean_spent": mean(r["spent"] for r in records),
                           "mean_utilization": mean(r["spent"] / r["compute_cap"] for r in records),
                           "mean_candidate_evaluations": mean(r["candidate_evaluations"] for r in records),
                           "mean_node_steps": mean(r["training_node_steps"] for r in records),
                           "mean_memory_updates": mean(r["training_memory_slot_updates"] for r in records),
                           "wins_over_zero": sum(s > .75 for s in scores)}
    comparisons = {}
    for method in METHODS:
        if method == "flat_evolution":
            continue
        d = [r["methods"][method]["holdout"]["mean"] -
             r["methods"]["flat_evolution"]["holdout"]["mean"] for r in rows]
        comparisons[method] = {"mean_delta": mean(d), "wins": sum(x > 0 for x in d),
                               "losses": sum(x < 0 for x in d), "ties": sum(x == 0 for x in d),
                               "paired_deltas": d}
    return {"schema": 1, "config": {**asdict(cfg), "seeds": list(cfg.seeds)},
            "status": "exploratory", "budget_unit": "node_updates_plus_memory_slot_updates",
            "compute_cap": cfg.compute_cap, "rows": rows, "summary": summary,
            "versus_flat_evolution": comparisons, "zero_reference": .75}


def runtime():
    identity = exploration_runtime()
    identity["sources"]["compute_research.py"] = sha256(Path(__file__).read_bytes()).hexdigest()
    return identity


def verify(path):
    _, payload = read_bundle(path, "discovery")
    if payload.get("experiment") != "compute-v1" or payload["runtime"] != runtime():
        raise ValueError("incompatible compute research bundle")
    if experiment(ComputeConfig(**payload["result"]["config"])) != payload["result"]:
        raise ValueError("compute replay mismatch")
    return {"integrity": "verified", "replay": "verified"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(800, 808)))
    parser.add_argument("--population", type=int, default=24)
    parser.add_argument("--episode-count", type=int, default=4)
    parser.add_argument("--length", type=int, default=24)
    parser.add_argument("--budget", type=int, default=4096)
    parser.add_argument("--output", default="results/compute.json")
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(args.verify), indent=2))
        return
    config = ComputeConfig(args.seeds, args.population, args.episode_count, args.length, args.budget)
    result = experiment(config)
    publish(args.output, "discovery", {"runtime": runtime(), "experiment": "compute-v1", "result": result})
    print(json.dumps({k: result[k] for k in ("compute_cap", "summary", "versus_flat_evolution")}, indent=2))


if __name__ == "__main__":
    main()
