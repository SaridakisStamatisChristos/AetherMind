"""Bounded local experiment runner with atomic JSON publication."""
import argparse
import json
import os
from pathlib import Path
import tempfile
from .evolution import Config, run


def publish(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         delete=False) as handle:
            name = handle.name
            json.dump(result, handle, sort_keys=True, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(name, path)
    finally:
        if name is not None and os.path.exists(name):
            os.unlink(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["awaken"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--population", type=int, default=24)
    parser.add_argument("--generations", type=int, default=12)
    parser.add_argument("--episode-count", type=int, default=4)
    parser.add_argument("--length", type=int, default=24)
    parser.add_argument("--fixed-strategy", action="store_true")
    parser.add_argument("--output", default="results/discovery.json")
    args = parser.parse_args()
    try:
        config = Config(args.seed, args.population, args.generations,
                        args.episode_count, args.length)
    except ValueError as exc:
        parser.error(str(exc))
    result = run(config, adaptive=not args.fixed_strategy)
    publish(args.output, result)
    print(json.dumps({k: result[k] for k in ("champion_id", "initial_best", "train", "holdout")},
                     indent=2))


if __name__ == "__main__":
    main()
