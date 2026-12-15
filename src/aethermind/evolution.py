"""Seeded architecture search with diversity, lineage, and held-out evaluation."""
from dataclasses import asdict, dataclass
from random import Random
from .genome import ADVANCED_OPS, OPS, Genome, genesis, mutate, recombine
from .advanced import advanced_episodes, advanced_evaluate, interventions
from .persistence import runtime_identity, clone_json
from .tasks import episodes, evaluate

STRATEGIES = ("mixed", "structural", "parametric", "fusion")


@dataclass(frozen=True)
class Config:
    seed: int = 42
    population: int = 24
    generations: int = 12
    episode_count: int = 4
    length: int = 24
    profile: str = "classic"
    restriction: str = "full"
    objective: str = "legacy"

    def __post_init__(self):
        if self.objective not in ("legacy", "performance"):
            raise ValueError("unknown fitness objective")
        if any(type(x) is not int for x in (self.seed, self.population, self.generations,
                                            self.episode_count, self.length)) or self.seed < 0:
            raise ValueError("require integer dimensions and nonnegative seed")
        if self.restriction not in ("full", "fixed_topology", "classic_ops"):
            raise ValueError("unknown search restriction")
        if self.profile not in ("classic", "advanced"):
            raise ValueError("unknown experiment profile")
        if not 4 <= self.population <= 512 or not 1 <= self.generations <= 1000:
            raise ValueError("population or generation outside limits")
        if not 1 <= self.episode_count <= 64 or not 4 <= self.length <= 512:
            raise ValueError("episode dimensions outside limits")


def rank(metrics, objective="legacy"):
    """Keep the original objective as a reference; performance removes the
    incentive to sacrifice task score for confidence or graph size."""
    if objective == "performance":
        return metrics["mean"]
    if objective == "legacy":
        return metrics["mean"] + .10 * metrics["calibration"] - .002 * metrics["nodes"]
    raise ValueError("unknown fitness objective")


def cell(metrics):
    return (min(9, int(metrics["activity"] * 10)),
            min(9, int(metrics["mean"] * 10)))


def restore(snapshot, config, adaptive, rng):
    """Rebuild derived search indexes from the recorded candidate history."""
    if snapshot["schema"] != 1 or snapshot["runtime"] != runtime_identity():
        raise ValueError("incompatible checkpoint runtime or schema")
    if snapshot["config"] != asdict(config) or snapshot["adaptive"] is not adaptive:
        raise ValueError("checkpoint configuration mismatch")
    start = snapshot["next_generation"]
    if type(start) is not int or not 1 <= start <= config.generations:
        raise ValueError("invalid generation boundary")
    history, lineage = clone_json(snapshot["history"]), clone_json(snapshot["lineage"])
    if len(history) != start or len(lineage) != start * config.population:
        raise ValueError("incomplete checkpoint history")
    archive, seen, champion = {}, {}, None
    rewards = {s: [1, 2] for s in STRATEGIES}
    for generation in range(start):
        ranked = []
        rows = lineage[generation * config.population:(generation + 1) * config.population]
        for row in rows:
            genome = Genome.from_record(row["genome"])
            identity, metrics = genome.identity, row["metrics"]
            strategy, parents = row["strategy"], row["parents"]
            if row["generation"] != generation or identity != row["id"]:
                raise ValueError("invalid lineage identity")
            if strategy not in (*STRATEGIES, "genesis", "elite"):
                raise ValueError("unknown lineage strategy")
            expected_parents = 0 if strategy == "genesis" else 2 if strategy == "fusion" else 1
            if (len(parents) != expected_parents or any(p not in seen for p in parents)
                    or (generation == 0) != (strategy == "genesis")):
                raise ValueError("invalid lineage parents")
            score = rank(metrics, config.objective)
            item = (score, identity, genome, metrics)
            ranked.append(item)
            key = cell(metrics)
            if key not in archive or item[:2] > archive[key][:2]:
                archive[key] = item
            if strategy in rewards:
                rewards[strategy][0] += int(score > seen[parents[0]][0])
                rewards[strategy][1] += 1
        best = max(ranked, key=lambda x: x[:2])
        if champion is None or best[:2] > champion[:2]:
            champion = best
        expected = {"generation": generation, "best": best[0], "best_ever": champion[0],
                    "occupied_cells": len(archive),
                    "strategy_trials": {s: list(v) for s, v in rewards.items()}}
        if history[generation] != expected:
            raise ValueError("checkpoint history mismatch")
        for item in ranked:
            if item[1] in seen and item[3] != seen[item[1]][3]:
                raise ValueError("inconsistent repeated genome evaluation")
            seen[item[1]] = item
    population = []
    for row in snapshot["population"]:
        genome = Genome.from_record(row["genome"])
        parents, strategy = tuple(row["parents"]), row["strategy"]
        expected_parents = 2 if strategy == "fusion" else 1
        if (strategy not in (*STRATEGIES, "elite") or len(parents) != expected_parents
                or any(p not in seen for p in parents)):
            raise ValueError("invalid pending candidate")
        score = None if strategy == "elite" else seen[parents[0]][0]
        if row["parent_score"] != score:
            raise ValueError("invalid pending parent score")
        if strategy == "elite" and (genome.identity != champion[1] or parents != (champion[1],)):
            raise ValueError("invalid pending elite")
        population.append((genome, parents, strategy, score))
    expected_size = config.population if start < config.generations else 0
    if len(population) != expected_size:
        raise ValueError("invalid pending population size")
    if population and (population[0][2] != "elite" or any(p[2] == "elite" for p in population[1:])):
        raise ValueError("invalid elite placement")
    version, state, gaussian = snapshot["rng"]
    rng.setstate((version, tuple(state), gaussian))
    return start, archive, history, lineage, rewards, population, history[0]["best"], champion


def run(config: Config, *, adaptive=True, snapshot=None, checkpoint=None, stop_after=None):
    """Run or resume at generation boundaries; stop_after is an absolute boundary.

    The callback receives detached JSON-compatible state after breeding the
    next population. No holdout evaluation occurs during an incomplete run.
    """
    rng = Random(config.seed)
    advanced = config.profile == "advanced"
    suite = advanced_episodes if advanced else episodes
    measure = advanced_evaluate if advanced else evaluate
    ops = ADVANCED_OPS if advanced and config.restriction != "classic_ops" else OPS
    train = suite(config.seed * 2, config.episode_count, config.length)
    # Test data is only consulted after selection terminates.
    archive, history, lineage = {}, [], []
    rewards = {s: [1, 2] for s in STRATEGIES}
    population = [(genesis(rng, ops=ops), (), "genesis", None) for _ in range(config.population)]
    initial_best = None
    champion = None
    start = 0
    if snapshot is not None:
        (start, archive, history, lineage, rewards, population,
         initial_best, champion) = restore(snapshot, config, adaptive, rng)
    if stop_after is not None and (checkpoint is None or type(stop_after) is not int
                                   or not start < stop_after <= config.generations):
        raise ValueError("stop_after requires a checkpoint and a future boundary")
    for generation in range(start, config.generations):
        ranked = []
        for genome, parents, strategy, parent_score in population:
            metrics = measure(genome, train)
            score = rank(metrics, config.objective)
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
        if generation + 1 < config.generations:
            elite = ranked[:max(2, config.population // 4)]
            pool = sorted(archive.values(), key=lambda i: i[:2])
            population = [(champion[2], (champion[1],), "elite", None)]
            while len(population) < config.population:
                parent = rng.choice(elite if rng.random() < .75 else pool)
                weights = [rewards[s][0] / rewards[s][1] + .1 for s in STRATEGIES]
                strategy = ("parametric" if config.restriction == "fixed_topology" else
                            rng.choices(STRATEGIES, weights=weights if adaptive else None)[0])
                ids = (parent[1],)
                if strategy == "fusion":
                    donor = rng.choice(pool)
                    child = recombine(parent[2], donor[2], rng)
                    ids += (donor[1],)
                else:
                    child = mutate(parent[2], rng, strategy, ops=ops)
                population.append((child, ids, strategy, parent[0]))
        else:
            population = []
        if checkpoint is not None:
            checkpoint(clone_json({
                "schema": 1, "runtime": runtime_identity(), "config": asdict(config),
                "adaptive": adaptive, "next_generation": generation + 1,
                "history": history, "lineage": lineage, "rng": rng.getstate(),
                "population": [{"genome": g.record(), "parents": list(p),
                                "strategy": s, "parent_score": score}
                               for g, p, s, score in population]}))
        if stop_after == generation + 1 and stop_after < config.generations:
            return None
    score, identity, genome, metrics = champion
    holdout = suite(config.seed * 2 + 1, config.episode_count * 2, config.length)
    result = {"schema": 1, "config": asdict(config), "adaptive": adaptive,
            "initial_best": initial_best, "champion_id": identity,
            "champion": genome.record(), "train": metrics,
            "holdout": measure(genome, holdout), "history": history,
            "archive": [{"cell": list(k), "id": v[1], "score": v[0]}
                        for k, v in sorted(archive.items())], "lineage": lineage}
    if advanced:
        result["interventions"] = interventions(genome, holdout)
    return result
