"""G6: frozen-genome transfer under prespecified environmental shifts."""
import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean
from .advanced import TASKS, Probe, advanced_episodes
from .compute_research import ComputeConfig, METHODS, search, measure, runtime as compute_runtime
from .genome import Genome, Mind
from .modular import ModularGenome, ModularMind
from .persistence import publish, read_bundle, canonical

WORLDS = ("in_distribution", "long_horizon", "dynamics_shift", "sensor_shift",
          "combined_shift", "switch_reset", "switch_continuous")
OOD = ("long_horizon", "dynamics_shift", "sensor_shift", "combined_shift",
       "switch_continuous")


@dataclass(frozen=True)
class TransferConfig(ComputeConfig):
    seeds: tuple = tuple(range(900, 908))
    budget: int = 4096

    def __post_init__(self):
        super().__post_init__()
        if self.length > 256:
            raise ValueError("transfer length must be <=256 before doubling")


def shifted_episodes(seed, count, length):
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
                    if t == 1 or (t < length - 1 and rng.random() < .10):
                        latent = a
                        x, y = (a, 1), None
                    elif t == length - 1 or rng.random() < .30:
                        x, y = (a, -1), latent
                    else:
                        x, y = (a, 0), None
                elif task == "context_switch":
                    if t == 1 or (t < length - 1 and rng.random() < .50):
                        latent = a
                        x, y = (0, a), None
                    else:
                        x, y = (a, 0), latent * a
                elif task == "interval":
                    if t == 1 or (t < length - 1 and rng.random() < .35):
                        age = 0
                        x, y = (1, 0), None
                    else:
                        age += 1
                        x, y = (0, a), 1 if age >= 3 else -1
                else:
                    if t == 1 or rng.random() < .35:
                        latent = rng.choice((-1, 1))
                    observation = latent if rng.random() < .60 else -latent
                    x, y = (observation, 0), latent
                xs.append(x)
                ys.append(y)
            result.append(Probe(task, tuple(xs), tuple(ys)))
    return tuple(result)



def attenuate(suite):
    # Scale both sensors, including cue magnitude; keep targets identical.
    return tuple(Probe(ep.task, tuple((.5 * a, .5 * b) for a, b in ep.inputs),
                       ep.targets) for ep in suite)


def switch_order(suite, seed):
    """Shuffle within task buckets, then interleave one segment per task."""
    rng = Random(seed)
    buckets = {t: [ep for ep in suite if ep.task == t] for t in TASKS}
    if not buckets[TASKS[0]] or len({len(v) for v in buckets.values()}) != 1:
        raise ValueError("require balanced task segments")
    for bucket in buckets.values():
        rng.shuffle(bucket)
    groups = []
    for i in range(len(buckets[TASKS[0]])):
        tasks = list(TASKS)
        rng.shuffle(tasks)
        groups.append(tuple(buckets[t][i] for t in tasks))
    return tuple(groups)


def worlds(cfg, seed):
    # Use G5's disjoint within-run holdout seed. Same underlying inputs for
    # amplitude and switching controls; no evaluation suite enters search.
    test_seed = seed * 2 + 1
    count, length = cfg.episode_count * 2, cfg.length
    original = advanced_episodes(test_seed, count, length)
    shifted = shifted_episodes(test_seed, count, length)
    groups = switch_order(original, test_seed)
    return {"in_distribution": original,
            "long_horizon": advanced_episodes(test_seed, count, length * 2),
            "dynamics_shift": shifted,
            "sensor_shift": attenuate(original),
            "combined_shift": attenuate(shifted_episodes(test_seed, count, length * 2)),
            "switch_reset": groups, "switch_continuous": groups}


def switch_measure(genome, groups, modular, *, reset_between):
    """Identical segments in both controls; only state reset policy differs."""
    m = ModularMind(genome) if modular else Mind(genome)
    losses = {t: [] for t in TASKS}
    correctness, confidence = [], []
    steps = 0
    for group in groups:
        m.reset()
        for ep in group:
            if reset_between:
                m.reset()
            for x, target in zip(ep.inputs, ep.targets, strict=True):
                y, c = m.step(x)
                steps += 1
                if target is not None:
                    losses[ep.task].append((y - target)**2 / 4)
                    correctness.append(float(abs(y - target) <= .5))
                    confidence.append((c + 1) / 2)
    tasks = {t: 1 - mean(v) for t, v in losses.items()}
    return {"tasks": tasks, "mean": mean(tasks.values()), "accuracy": mean(correctness),
            "brier": mean((p - y)**2 for p, y in zip(confidence, correctness, strict=True)),
            "sensory_steps": steps}


def transfer(result, suites, method):
    modular = method.startswith("modular")
    g = (ModularGenome if modular else Genome).from_record(result["champion"])
    identity = g.identity
    if identity != result["champion_id"]:
        raise ValueError("champion identity mismatch")
    scores = {}
    for world in WORLDS:
        if world.startswith("switch"):
            scores[world] = switch_measure(g, suites[world], modular,
                                          reset_between=world == "switch_reset")
        else:
            scores[world] = measure(g, suites[world], modular)
    for t in TASKS:
        if abs(scores["in_distribution"]["tasks"][t] - result["holdout"]["tasks"][t]) > 1e-12:
            raise ValueError("in-distribution evaluation mismatch")
        if abs(scores["switch_reset"]["tasks"][t] - scores["in_distribution"]["tasks"][t]) > 1e-12:
            raise ValueError("switch reset control mismatch")
    if g.identity != identity:
        raise ValueError("genome changed during frozen evaluation")
    return {"champion_id": identity, "worlds": scores,
            "ood_mean": mean(scores[w]["mean"] for w in OOD),
            "worst_ood": min(scores[w]["mean"] for w in OOD),
            "switch_delta": scores["switch_continuous"]["mean"] - scores["switch_reset"]["mean"]}


def experiment(cfg, *, executor=None):
    execute = search if executor is None else executor
    rows = []
    for seed in cfg.seeds:
        # All selections complete before construction of the shifted suites.
        training = {m: execute(cfg, seed, m) for m in METHODS}
        suites = worlds(cfg, seed)
        suite_hashes = {w: sha256(canonical([[[ep.task, ep.inputs, ep.targets] for ep in group]
                         for group in suites[w]] if w.startswith("switch") else
                         [[ep.task, ep.inputs, ep.targets] for ep in suites[w]])).hexdigest()
                        for w in WORLDS}
        methods = {}
        for m in METHODS:
            r = training[m]
            if r["spent"] > cfg.compute_cap:
                raise ValueError("training exceeded compute cap")
            methods[m] = {"training": r, "transfer": transfer(r, suites, m)}
        rows.append({"seed": seed, "suite_sha256": suite_hashes, "methods": methods})
    summary = {}
    for m in METHODS:
        records = [r["methods"][m]["transfer"] for r in rows]
        summary[m] = {"world_means": {w: mean(r["worlds"][w]["mean"] for r in records) for w in WORLDS},
                      "world_accuracy": {w: mean(r["worlds"][w]["accuracy"] for r in records) for w in WORLDS},
                      "world_task_means": {w: {t: mean(r["worlds"][w]["tasks"][t] for r in records)
                                             for t in TASKS} for w in WORLDS},
                      "ood_mean": mean(r["ood_mean"] for r in records),
                      "mean_worst_ood": mean(r["worst_ood"] for r in records),
                      "mean_switch_delta": mean(r["switch_delta"] for r in records),
                      "wins_over_zero_all_ood": sum(all(r["worlds"][w]["mean"] > .75 for w in OOD)
                                                     for r in records)}
    comparisons = {}
    for m in METHODS:
        if m == "flat_evolution":
            continue
        d = [r["methods"][m]["transfer"]["ood_mean"] -
             r["methods"]["flat_evolution"]["transfer"]["ood_mean"] for r in rows]
        comparisons[m] = {"mean_delta": mean(d), "wins": sum(x > 0 for x in d),
                          "losses": sum(x < 0 for x in d), "ties": sum(x == 0 for x in d),
                          "paired_deltas": d}
    return {"schema": 1, "config": {**asdict(cfg), "seeds": list(cfg.seeds)},
            "status": "exploratory", "compute_cap": cfg.compute_cap, "rows": rows,
            "summary": summary, "versus_flat_evolution": comparisons, "zero_reference": .75}


def runtime():
    identity = compute_runtime()
    identity["sources"]["transfer.py"] = sha256(Path(__file__).read_bytes()).hexdigest()
    return identity


def verify(path):
    _, payload = read_bundle(path, "discovery")
    if payload.get("experiment") != "transfer-v1" or payload["runtime"] != runtime():
        raise ValueError("incompatible transfer bundle")
    if experiment(TransferConfig(**payload["result"]["config"])) != payload["result"]:
        raise ValueError("transfer replay mismatch")
    return {"integrity": "verified", "replay": "verified"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(900, 908)))
    parser.add_argument("--population", type=int, default=24)
    parser.add_argument("--episode-count", type=int, default=4)
    parser.add_argument("--length", type=int, default=24)
    parser.add_argument("--budget", type=int, default=4096)
    parser.add_argument("--output", default="results/transfer.json")
    args = parser.parse_args()
    if args.verify:
        print(json.dumps(verify(args.verify), indent=2))
        return
    cfg = TransferConfig(args.seeds, args.population, args.episode_count, args.length, args.budget)
    result = experiment(cfg)
    publish(args.output, "discovery", {"runtime": runtime(), "experiment": "transfer-v1", "result": result})
    print(json.dumps({k: result[k] for k in ("compute_cap", "summary", "versus_flat_evolution")}, indent=2))


if __name__ == "__main__":
    main()
