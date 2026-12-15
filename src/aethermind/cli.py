"""Local experiment runner with restartable evolutionary state."""
import argparse
import json
from pathlib import Path
from .evolution import Config, run
from .benchmark import BenchmarkConfig, benchmark
from .persistence import publish, read_bundle, runtime_identity


def verify(path, replay=False):
    kind, payload = read_bundle(path)
    if replay:
        if payload["runtime"] != runtime_identity():
            raise ValueError("replay requires matching runtime and sources")
        if kind == "discovery":
            expected = run(Config(**payload["result"]["config"]),
                           adaptive=payload["result"]["adaptive"])
            if expected != payload["result"]:
                raise ValueError("discovery replay mismatch")
        elif kind == "benchmark":
            if benchmark(BenchmarkConfig(**payload["result"]["config"])) != payload["result"]:
                raise ValueError("benchmark replay mismatch")
        else:
            captured = []
            run(Config(**payload["config"]), adaptive=payload["adaptive"],
                checkpoint=lambda state: captured.append(state),
                stop_after=payload["next_generation"])
            if not captured or captured[-1] != payload:
                raise ValueError("checkpoint replay mismatch")
    return {"kind": kind, "integrity": "verified", "replay": "verified" if replay else "not run"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    awaken = commands.add_parser("awaken")
    awaken.add_argument("--seed", type=int, default=42)
    awaken.add_argument("--population", type=int, default=24)
    awaken.add_argument("--generations", type=int, default=12)
    awaken.add_argument("--episode-count", type=int, default=4)
    awaken.add_argument("--length", type=int, default=24)
    awaken.add_argument("--fixed-strategy", action="store_true")
    awaken.add_argument("--profile", choices=["classic", "advanced"], default="classic")
    awaken.add_argument("--objective", choices=["legacy", "performance"], default="legacy")
    resume = commands.add_parser("resume")
    resume.add_argument("source")
    for command in (awaken, resume):
        command.add_argument("--checkpoint")
        command.add_argument("--stop-after", type=int)
        command.add_argument("--output", default="results/discovery.json")
    check = commands.add_parser("verify")
    check.add_argument("source")
    check.add_argument("--replay", action="store_true")
    bench = commands.add_parser("benchmark")
    bench.add_argument("--seeds", nargs="+", type=int, default=list(range(100, 112)))
    bench.add_argument("--population", type=int, default=24)
    bench.add_argument("--generations", type=int, default=12)
    bench.add_argument("--episode-count", type=int, default=4)
    bench.add_argument("--length", type=int, default=24)
    bench.add_argument("--objective", choices=["legacy", "performance"], default="legacy")
    bench.add_argument("--output", default="results/benchmark.json")
    args = parser.parse_args()
    try:
        if args.command == "verify":
            print(json.dumps(verify(args.source, args.replay), indent=2))
            return
        if args.command == "benchmark":
            config = BenchmarkConfig(args.seeds, args.population, args.generations,
                                     args.episode_count, args.length, args.objective)
            result = benchmark(config)
            publish(args.output, "benchmark", {"runtime": runtime_identity(), "result": result})
            print(json.dumps(result["summary"], indent=2))
            return
        snapshot = None
        if args.command == "resume":
            _, snapshot = read_bundle(args.source, "checkpoint")
            config = Config(**snapshot["config"])
            adaptive = snapshot["adaptive"]
            checkpoint = args.checkpoint or args.source
            if Path(args.source).resolve() == Path(args.output).resolve():
                raise ValueError("resume source and discovery output must differ")
        else:
            config = Config(args.seed, args.population, args.generations,
                            args.episode_count, args.length, args.profile, objective=args.objective)
            adaptive = not args.fixed_strategy
            checkpoint = args.checkpoint
        if checkpoint and Path(checkpoint).resolve() == Path(args.output).resolve():
            raise ValueError("checkpoint and discovery output must differ")
        callback = (lambda state: publish(checkpoint, "checkpoint", state)) if checkpoint else None
        result = run(config, adaptive=adaptive, snapshot=snapshot,
                     checkpoint=callback, stop_after=args.stop_after)
        if result is None:
            print(json.dumps({"status": "paused", "checkpoint": str(checkpoint)}))
            return
        publish(args.output, "discovery", {"runtime": runtime_identity(), "result": result})
        print(json.dumps({k: result[k] for k in ("champion_id", "initial_best", "train", "holdout")},
                         indent=2))
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
