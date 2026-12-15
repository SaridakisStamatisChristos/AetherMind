"""Cognitive probes with task cues, partial observability, and causal ablations.

All scored targets are +/-1. Unscored steps affect state but not the loss.
Confidence estimates probability of a correct prediction, not consciousness.
"""
from dataclasses import dataclass
from random import Random
from .genome import Mind

TASKS = ("cue_recall", "context_switch", "interval", "hidden_signal")


@dataclass(frozen=True)
class Probe:
    task: str
    inputs: tuple
    targets: tuple  # None denotes an unscored step.


def advanced_episodes(seed, count=8, length=24):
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
                    if t == 1 or (t < length - 1 and rng.random() < .25):
                        latent = a
                        x, y = (a, 1), None
                    elif t == length - 1 or rng.random() < .40:
                        x, y = (a, -1), latent
                    else:
                        x, y = (a, 0), None
                elif task == "context_switch":
                    if t == 1 or (t < length - 1 and rng.random() < .30):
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
                        x, y = (0, a), 1 if age >= 3 else -1
                else:
                    if t == 1 or rng.random() < .15:
                        latent = rng.choice((-1, 1))
                    observation = latent if rng.random() < .75 else -latent
                    x, y = (observation, 0), latent
                xs.append(x)
                ys.append(y)
            result.append(Probe(task, tuple(xs), tuple(ys)))
    return tuple(result)


def _mean(values):
    return sum(values) / len(values)


def advanced_evaluate(genome, suite, intervention="none", node=None):
    """Same sensory stream across counterfactuals; no target enters the runtime."""
    if intervention not in ("none", "reset", "lesion", "output_clamp"):
        raise ValueError("unknown intervention")
    if intervention == "lesion" and (type(node) is not int or not 0 <= node < len(genome.nodes)):
        raise ValueError("invalid lesion node")
    mind = Mind(genome)
    errors = {task: [] for task in TASKS}
    confidence, correctness, activity = [], [], []
    for ep in suite:
        mind.reset()
        for x, target in zip(ep.inputs, ep.targets, strict=True):
            if intervention == "reset":
                mind.reset()
            elif intervention in ("lesion", "output_clamp"):
                state = list(mind.state)
                indices = (node,) if intervention == "lesion" else tuple(j - 2 for j in genome.outputs)
                for j in indices:
                    state[j] = 0.
                mind.state = tuple(state)
            y, c = mind.step(x)
            activity.append(_mean([abs(v) for v in mind.state]))
            if target is None:
                continue
            errors[ep.task].append((y - target) ** 2 / 4)
            correctness.append(float(abs(y - target) <= .5))
            confidence.append((c + 1) / 2)
    if not confidence or any(not v for v in errors.values()):
        raise ValueError("incomplete advanced suite")
    scores = {t: 1 - _mean(v) for t, v in errors.items()}
    accuracy = _mean(correctness)
    brier = _mean([(p - c) ** 2 for p, c in zip(confidence, correctness, strict=True)])
    # In-sample constant calibration reference: descriptive, not a trained baseline.
    constant_brier = accuracy * (1 - accuracy)
    return {"tasks": scores, "mean": _mean(list(scores.values())),
            "calibration": 1 - brier, "activity": _mean(activity),
            "nodes": len(genome.nodes), "accuracy": accuracy,
            "brier": brier, "constant_brier": constant_brier,
            "calibration_gain": constant_brier - brier, "scored_steps": len(confidence)}


def interventions(genome, suite):
    """Paired recurrent-state ablations on the final held-out suite only.

    Node lesions zero the previous state of one node, not its current output.
    No attribution of subjective experience or unique causal mechanism follows.
    """
    base = advanced_evaluate(genome, suite)
    reset = advanced_evaluate(genome, suite, "reset")
    output = advanced_evaluate(genome, suite, "output_clamp")
    lesions = []
    for i, g in enumerate(genome.nodes):
        m = advanced_evaluate(genome, suite, "lesion", i)
        lesions.append({"node": i, "op": g.op, "mean": m["mean"],
                        "delta": base["mean"] - m["mean"],
                        "calibration_delta": base["calibration"] - m["calibration"]})
    return {"intact": base, "reset": reset, "output_clamp": output,
            "memory_delta": base["mean"] - reset["mean"],
            "output_feedback_delta": base["mean"] - output["mean"],
            "lesions": lesions}
