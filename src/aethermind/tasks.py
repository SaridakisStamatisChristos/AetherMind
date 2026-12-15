"""Seeded behavioral probes with independent episodes and delayed feedback."""
from dataclasses import dataclass
from random import Random
from .genome import Mind


@dataclass(frozen=True)
class Episode:
    task: str
    inputs: tuple
    targets: tuple


TASKS = ("delay", "select", "parity", "predict")


def episodes(seed: int, count=8, length=24):
    if count < 1 or length < 4:
        raise ValueError("invalid episode shape")
    rng = Random(seed)
    result = []
    for task in TASKS:
        for _ in range(count):
            xs, ys = [], []
            prev, parity, phase = 0, 1, rng.choice((-1, 1))
            for t in range(length):
                a, b = rng.choice((-1, 1)), rng.choice((-1, 1))
                if task == "delay":
                    target = prev
                    prev = a
                elif task == "select":
                    target = a if b > 0 else -a
                elif task == "parity":
                    parity *= a
                    target = parity
                else:
                    a = phase * (-1 if t % 2 else 1)
                    target = -a
                xs.append((a, b))
                ys.append(target)
            result.append(Episode(task, tuple(xs), tuple(ys)))
    return tuple(result)


def evaluate(genome, suite):
    """Return bounded task scores, confidence calibration and behavior descriptor.

    Second output predicts whether first output has absolute error <= .5.
    Calibration is observational, not a subjective awareness measurement.
    """
    mind = Mind(genome)
    errors = {task: [] for task in TASKS}
    confidence, activity = [], []
    for ep in suite:
        mind.reset()
        for x, target in zip(ep.inputs, ep.targets, strict=True):
            y, c = mind.step(x)
            err = abs(y - target)
            errors[ep.task].append((y - target) ** 2 / 4)
            confidence.append(((c + 1) / 2 - float(err <= .5)) ** 2)
            activity.append(sum(abs(v) for v in mind.state) / len(mind.state))
    if not confidence or any(not errors[t] for t in TASKS):
        raise ValueError("incomplete task suite")
    scores = {t: 1 - sum(v) / len(v) for t, v in errors.items()}
    return {"tasks": scores, "mean": sum(scores.values()) / len(scores),
            "calibration": 1 - sum(confidence) / len(confidence),
            "activity": sum(activity) / len(activity),
            "nodes": len(genome.nodes)}
