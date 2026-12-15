"""Seeded architecture search with diversity, lineage, and held-out evaluation."""
from dataclasses import asdict, dataclass
from random import Random
from .genome import genesis, mutate, recombine
from .tasks import episodes, evaluate

STRATEGIES = ("mixed", "structural", "parametric", "fusion")


@dataclass(frozen=True)
class Config:
    seed: int = 42
    population: int = 24
    generations: int = 12
    episode_count: int = 4
    length: int = 24

    def __post_init__(self):
        if not 4 <= self.population <= 512 or not 1 <= self.generations <= 1000:
            raise ValueError("population or generation outside limits")
        if not 1 <= self.episode_count <= 64 or not 4 <= self.length <= 512:
            raise ValueError("episode dimensions outside limits")


def rank(metrics):
    return metrics["mean"] + .10 * metrics["calibration"] - .002 * metrics["nodes"]


def cell(metrics):
    return (min(9, int(metrics["activity"] * 10)),
            min(9, int(metrics["mean"] * 10)))


def run(config: Config, *, adaptive=True):
    rng = Random(config.seed)
    train = episodes(config.seed * 2, config.episode_count, config.length)
    # Test data is only consulted after selection terminates.
    holdout = episodes(config.seed * 2 + 1, config.episode_count * 2, config.length)
    archive, history, lineage = {}, [], []
    rewards = {s: [1, 2] for s in STRATEGIES}
    population = [(genesis(rng), (), "genesis", None) for _ in range(config.population)]
    initial_best = None
    champion = None
    for generation in range(config.generations):
        ranked = []
        for genome, parents, strategy, parent_score in population:
            metrics = evaluate(genome, train)
            score = rank(metrics)
            item = (score, genome.identity, genome, metrics)
            ranked.append(item)
            lineage.append({"generation": generation, "id": genome.identity,
                            "parents": list(parents), "strategy": strategy,
                            "genome": genome.record(), "metrics": metrics})
            key = cell(metrics)
            if key not in archive or item[:2] > archive[key][:2]:
                archive[key] = item
            if strategy in rewards:
                rewards[strategy][0] += int(score > parent_score)
                rewards[strategy][1] += 1
        ranked.sort(key=lambda i: i[:2], reverse=True)
        if initial_best is None:
            initial_best = ranked[0][0]
        if champion is None or ranked[0][:2] > champion[:2]:
            champion = ranked[0]
        history.append({"generation": generation, "best": ranked[0][0],
                        "best_ever": champion[0], "occupied_cells": len(archive),
                        "strategy_trials": {s: list(v) for s, v in rewards.items()}})
        if generation + 1 == config.generations:
            break
        elite = ranked[:max(2, config.population // 4)]
        pool = sorted(archive.values(), key=lambda i: i[:2])
        population = [(champion[2], (champion[1],), "elite", None)]
        while len(population) < config.population:
            parent = rng.choice(elite if rng.random() < .75 else pool)
            weights = [rewards[s][0] / rewards[s][1] + .1 for s in STRATEGIES]
            strategy = rng.choices(STRATEGIES, weights=weights if adaptive else None)[0]
            ids = (parent[1],)
            if strategy == "fusion":
                donor = rng.choice(pool)
                child = recombine(parent[2], donor[2], rng)
                ids += (donor[1],)
            else:
                child = mutate(parent[2], rng, strategy)
            population.append((child, ids, strategy, parent[0]))
    score, identity, genome, metrics = champion
    return {"schema": 1, "config": asdict(config), "adaptive": adaptive,
            "initial_best": initial_best, "champion_id": identity,
            "champion": genome.record(), "train": metrics,
            "holdout": evaluate(genome, holdout), "history": history,
            "archive": [{"cell": list(k), "id": v[1], "score": v[0]}
                        for k, v in sorted(archive.items())], "lineage": lineage}
