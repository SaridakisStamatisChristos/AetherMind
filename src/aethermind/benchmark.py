"""Matched candidate-budget exploratory experiments; no holdout-based selection."""
from dataclasses import asdict, dataclass
from hashlib import sha256
from random import Random
from statistics import mean, median
from .advanced import advanced_episodes, advanced_evaluate, interventions, TASKS
from .evolution import Config, rank, run
from .genome import ADVANCED_OPS, Gene, Genome, genesis
from .persistence import canonical

METHODS = ("adaptive", "uniform", "fixed_topology", "classic_ops", "random")


@dataclass(frozen=True)
class BenchmarkConfig:
    seeds: tuple = tuple(range(100, 112))
    population: int = 24
    generations: int = 12
    episode_count: int = 4
    length: int = 24
    objective: str = "legacy"

    def __post_init__(self):
        if not isinstance(self.seeds, (list, tuple)):
            raise ValueError("seeds must be a sequence")
        object.__setattr__(self, "seeds", tuple(self.seeds))
        if (not 2 <= len(self.seeds) <= 64
                or any(type(s) is not int or s < 0 for s in self.seeds)
                or len(set(self.seeds)) != len(self.seeds)):
            raise ValueError("require 2–64 distinct nonnegative integer seeds")
        Config(0, self.population, self.generations, self.episode_count, self.length,
               "advanced", objective=self.objective)
        if len(self.seeds) * self.population * self.generations * len(METHODS) > 250000:
            raise ValueError("benchmark candidate budget exceeds 250000")

    def experiment(self, seed, restriction="full"):
        return Config(seed, self.population, self.generations, self.episode_count,
                      self.length, "advanced", restriction, self.objective)


def random_search(config):
    """Independent sampling, same starting population and exact evaluation count.

    After the common initial four-node population, sample size uniformly in [1,8].
    The size prior is fixed before evaluation and never tuned on the holdout.
    """
    rng = Random(config.seed)
    train = advanced_episodes(config.seed * 2, config.episode_count, config.length)
    rows, champion = [], None
    budget = config.population * config.generations
    for i in range(budget):
        n = 4 if i < config.population else rng.randint(1, 8)
        g = genesis(rng, n, ops=ADVANCED_OPS)
        metrics = advanced_evaluate(g, train)
        score = rank(metrics, config.objective)
        identity = g.identity
        item = (score, identity, g, metrics)
        rows.append({"id": identity, "metrics": metrics})
        if champion is None or item[:2] > champion[:2]:
            champion = item
    _, identity, g, metrics = champion
    holdout = advanced_episodes(config.seed * 2 + 1, config.episode_count * 2, config.length)
    return {"champion_id": identity, "champion": g.record(), "train": metrics,
            "holdout": advanced_evaluate(g, holdout), "lineage": rows,
            "interventions": interventions(g, holdout)}


def compact(result, config):
    rows = result["lineage"]
    trace = [{"id": row["id"], "rank": rank(row["metrics"], config.objective),
              "nodes": row["metrics"]["nodes"]} for row in rows]
    if len(trace) != config.population * config.generations:
        raise ValueError("unequal candidate evaluation budget")
    best = max(trace, key=lambda row: (row["rank"], row["id"]))
    if best["id"] != result["champion_id"] or best["rank"] != rank(result["train"], config.objective):
        raise ValueError("champion inconsistent with training selection")
    return {"candidate_evaluations": len(trace),
            "training_node_steps": sum(row["nodes"] for row in trace)
                                   * len(TASKS) * config.episode_count * config.length,
            "unique_genomes": len({row["id"] for row in trace}),
            "initial_ids": [row["id"] for row in trace[:config.population]],
            "trace_sha256": sha256(canonical(trace)).hexdigest(),
            "trace": trace, "champion_id": result["champion_id"],
            "champion": result["champion"], "train": result["train"],
            "holdout": result["holdout"],
            "memory_delta": result["interventions"]["memory_delta"],
            "output_feedback_delta": result["interventions"]["output_feedback_delta"]}


def paired_summary(rows):
    by_method = {}
    for method in METHODS:
        scores = [row["methods"][method]["holdout"]["mean"] for row in rows]
        metrics = [row["methods"][method]["holdout"] for row in rows]
        by_method[method] = {"mean": mean(scores), "median": median(scores),
                             "minimum": min(scores), "maximum": max(scores),
                             "accuracy": mean(m["accuracy"] for m in metrics),
                             "brier": mean(m["brier"] for m in metrics),
                             "task_means": {t: mean(m["tasks"][t] for m in metrics) for t in TASKS},
                             "mean_training_node_steps": mean(
                                 r["methods"][method]["training_node_steps"] for r in rows),
                             "mean_memory_delta": mean(r["methods"][method]["memory_delta"] for r in rows)}
    comparisons = {}
    for method in METHODS[1:]:
        differences = [row["methods"]["adaptive"]["holdout"]["mean"] -
                       row["methods"][method]["holdout"]["mean"] for row in rows]
        comparisons[method] = {"mean_delta": mean(differences), "median_delta": median(differences),
                               "wins": sum(d > 0 for d in differences),
                               "ties": sum(d == 0 for d in differences),
                               "losses": sum(d < 0 for d in differences),
                               "paired_deltas": differences}
    return {"methods": by_method, "adaptive_minus_baselines": comparisons,
            "zero_predictor_mean": mean(r["zero_reference"]["mean"] for r in rows),
            "seed_count": len(rows)}


def benchmark(config):
    rows = []
    for seed in config.seeds:
        full = config.experiment(seed)
        methods = {
            "adaptive": compact(run(full), full),
            "uniform": compact(run(full, adaptive=False), full),
        }
        for restriction in ("fixed_topology", "classic_ops"):
            c = config.experiment(seed, restriction)
            methods[restriction] = compact(run(c), c)
        methods["random"] = compact(random_search(full), full)
        common = methods["adaptive"]["initial_ids"]
        if any(methods[m]["initial_ids"] != common for m in ("uniform", "fixed_topology", "random")):
            raise ValueError("common initialization violated")
        zero = Genome((Gene("sum", 0, 0, 0, 0, 0),), (2, 2))
        suite = advanced_episodes(seed * 2 + 1, config.episode_count * 2, config.length)
        rows.append({"seed": seed, "methods": methods,
                     "zero_reference": advanced_evaluate(zero, suite)})
    return {"schema": 1, "config": {**asdict(config), "seeds": list(config.seeds)},
            "status": "exploratory", "primary_metric": "heldout_mean_normalized_squared_score",
            "budget_unit": "training_candidate_evaluations",
            "rows": rows, "summary": paired_summary(rows)}
