"""Shared method-boundary recovery for extended research campaigns G3–G6."""
import argparse
from dataclasses import asdict, fields
from hashlib import sha256
import json
from pathlib import Path
from . import curriculum, exploration, compute_research, transfer
from .genome import Genome
from .modular import ModularGenome
from .persistence import clone_json, publish, read_bundle

CAMPAIGNS = {
    "g3": (curriculum, curriculum.CurriculumConfig),
    "g4": (exploration, exploration.ExplorationConfig),
    "g5": (compute_research, compute_research.ComputeConfig),
    "g6": (transfer, transfer.TransferConfig),
}


def config_record(cfg):
    return {**asdict(cfg), "seeds": list(cfg.seeds)}


def runtime(campaign):
    module, _ = CAMPAIGNS[campaign]
    value = module.runtime()
    value["sources"]["research_recovery.py"] = sha256(Path(__file__).read_bytes()).hexdigest()
    return value


def schedule(campaign, cfg):
    module, cls = CAMPAIGNS[campaign]
    if type(cfg) is not cls:
        raise ValueError("configuration belongs to a different campaign")
    return [(s, m) for s in cfg.seeds for m in module.METHODS]


def validate_run(campaign, cfg, method, result):
    lineage = result["lineage"]
    if not lineage or len(lineage) != result["candidate_evaluations"]:
        raise ValueError("invalid candidate count")
    compute = campaign in ("g5", "g6")
    modular = not compute or method.startswith("modular")
    cls = ModularGenome if modular else Genome
    seen, pending = set(), set()
    stage = -1
    total_cost = 0
    for i, row in enumerate(lineage):
        genome = cls.from_record(row["genome"])
        if genome.identity != row["id"]:
            raise ValueError("invalid genome identity")
        if compute:
            if row["index"] != i or not set(row["parents"]) <= seen:
                raise ValueError("invalid sequential ancestry")
            nodes, slots = compute_research.resource_cost(genome, modular, cfg.sensory_steps)
            total_cost += nodes + slots
            if (row["cost"] != nodes + slots or row["cumulative_cost"] != total_cost
                    or row["metrics"]["node_steps"] != nodes
                    or row["metrics"]["memory_slot_updates"] != slots):
                raise ValueError("invalid compute ledger")
            seen.add(row["id"])
        else:
            generation = i // cfg.population
            if generation != stage:
                seen.update(pending)
                pending = set()
                stage = generation
            if row["generation"] != generation or not set(row["parents"]) <= seen:
                raise ValueError("invalid generational ancestry")
            pending.add(row["id"])
    if compute:
        rejected = result["first_unaffordable"]
        g = cls.from_record(rejected["genome"])
        cost = sum(compute_research.resource_cost(g, modular, cfg.sensory_steps))
        if (len(lineage) < cfg.population or result["compute_cap"] != cfg.compute_cap
                or result["spent"] != total_cost or result["unused"] != cfg.compute_cap - total_cost
                or not 0 <= result["unused"] < cost or rejected["cost"] != cost
                or rejected["id"] != g.identity
                or result["training_node_steps"] != sum(r["metrics"]["node_steps"] for r in lineage)
                or result["training_memory_slot_updates"] != sum(r["metrics"]["memory_slot_updates"] for r in lineage)):
            raise ValueError("invalid resource ceiling")
    else:
        if len(lineage) != cfg.population * cfg.generations:
            raise ValueError("invalid generational budget")
    eligible = [r for r in lineage if r["level"] == 2] if campaign == "g3" else lineage
    if not eligible:
        raise ValueError("no eligible champion")
    winner = max(eligible, key=lambda r: (r["metrics"]["mean"], r["id"]))
    if (winner["id"] != result["champion_id"] or winner["genome"] != result["champion"]
            or winner["metrics"] != result["train"]):
        raise ValueError("invalid champion")


def validate_prefix(campaign, cfg, completed):
    expected = schedule(campaign, cfg)
    if not isinstance(completed, list) or not 0 < len(completed) <= len(expected):
        raise ValueError("invalid completed prefix")
    for row, pair in zip(completed, expected):
        if (row["seed"], row["method"]) != pair:
            raise ValueError("invalid checkpoint run order")
        validate_run(campaign, cfg, row["method"], row["result"])


def run(campaign, cfg, *, snapshot=None, checkpoint=None, stop_after=None):
    """Reuse completed training searches; recompute summaries/transfer at end."""
    module, _ = CAMPAIGNS[campaign]
    expected = schedule(campaign, cfg)
    completed = []
    identity = runtime(campaign)
    if snapshot is not None:
        if (snapshot["schema"] != 1 or snapshot["experiment"] != "extended-checkpoint-v1"
                or snapshot["campaign"] != campaign or snapshot["config"] != config_record(cfg)
                or snapshot["runtime"] != identity):
            raise ValueError("incompatible extended checkpoint")
        completed = clone_json(snapshot["completed"])
        validate_prefix(campaign, cfg, completed)
    if stop_after is not None and (checkpoint is None or type(stop_after) is not int
                                   or not len(completed) < stop_after <= len(expected)):
        raise ValueError("stop_after requires a checkpoint and future method boundary")
    for seed, method in expected[len(completed):]:
        result = module.search(cfg, seed, method)
        validate_run(campaign, cfg, method, result)
        completed.append({"seed": seed, "method": method, "result": result})
        if checkpoint is not None:
            checkpoint(clone_json({"schema": 1, "experiment": "extended-checkpoint-v1",
                                   "campaign": campaign, "runtime": identity,
                                   "config": config_record(cfg), "completed": completed}))
        if stop_after == len(completed) and len(completed) < len(expected):
            return None
    cached = {(r["seed"], r["method"]): r["result"] for r in completed}

    def execute(requested_cfg, seed, method):
        if requested_cfg != cfg:
            raise ValueError("executor configuration mismatch")
        return cached.pop((seed, method))

    result = module.experiment(cfg, executor=execute)
    if cached:
        raise ValueError("unused cached searches")
    return result


def bundle(campaign, result):
    return {"experiment": "extended-research-v1", "campaign": campaign,
            "runtime": runtime(campaign), "result": result}


def verify(path):
    kind, payload = read_bundle(path)
    campaign = payload["campaign"]
    module, cls = CAMPAIGNS[campaign]
    if payload["runtime"] != runtime(campaign):
        raise ValueError("incompatible extended runtime")
    if kind == "checkpoint" and payload["experiment"] == "extended-checkpoint-v1":
        cfg = cls(**payload["config"])
        validate_prefix(campaign, cfg, payload["completed"])
        last = []
        run(campaign, cfg, checkpoint=lambda s: last.__setitem__(slice(None), [s]),
            stop_after=len(payload["completed"]))
        if last[0] != payload:
            raise ValueError("extended checkpoint replay mismatch")
    elif kind == "discovery" and payload["experiment"] == "extended-research-v1":
        cfg = cls(**payload["result"]["config"])
        if module.experiment(cfg) != payload["result"]:
            raise ValueError("extended result replay mismatch")
    else:
        raise ValueError("unknown extended bundle")
    return {"integrity": "verified", "replay": "verified", "campaign": campaign}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("run")
    start.add_argument("campaign", choices=CAMPAIGNS)
    start.add_argument("--seeds", nargs="+", type=int)
    for name in ("population", "generations", "episode-count", "length", "budget"):
        start.add_argument("--" + name, type=int)
    start.add_argument("--mastery", type=float)
    resume = commands.add_parser("resume")
    resume.add_argument("source")
    for command in (start, resume):
        command.add_argument("--checkpoint")
        command.add_argument("--stop-after", type=int)
        command.add_argument("--output")
    check = commands.add_parser("verify")
    check.add_argument("source")
    args = parser.parse_args()
    if args.command == "verify":
        print(json.dumps(verify(args.source), indent=2))
        return
    snapshot = None
    if args.command == "resume":
        _, snapshot = read_bundle(args.source, "checkpoint")
        campaign = snapshot["campaign"]
        cfg = CAMPAIGNS[campaign][1](**snapshot["config"])
        checkpoint = args.checkpoint or args.source
    else:
        campaign = args.campaign
        cls = CAMPAIGNS[campaign][1]
        allowed = {f.name for f in fields(cls)}
        kwargs = {}
        for name in ("seeds", "population", "generations", "episode_count", "length", "budget", "mastery"):
            value = getattr(args, name)
            if value is not None:
                if name not in allowed:
                    parser.error(f"{name} is not valid for {campaign}")
                kwargs[name] = value
        cfg = cls(**kwargs)
        checkpoint = args.checkpoint
    output = args.output or f"results/{campaign}-extended.json"
    if checkpoint and Path(checkpoint).resolve() == Path(output).resolve():
        parser.error("checkpoint and result must differ")
    if args.command == "resume" and Path(args.source).resolve() == Path(output).resolve():
        parser.error("source and result must differ")
    result = run(campaign, cfg, snapshot=snapshot, stop_after=args.stop_after,
                 checkpoint=(lambda s: publish(checkpoint, "checkpoint", s)) if checkpoint else None)
    if result is None:
        print(json.dumps({"status": "paused", "checkpoint": checkpoint}))
        return
    publish(output, "discovery", bundle(campaign, result))
    print(json.dumps({"campaign": campaign, "summary": result["summary"]}, indent=2))


if __name__ == "__main__":
    main()
