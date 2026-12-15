"""Constructive representation witnesses; never imported by the search engine."""
import json
from statistics import mean
from .advanced import advanced_episodes
from .genome import Gene, Genome, Mind
from .modular import ModularGenome, ModularMind


def copy_graph():
    return Genome((Gene("sum", 0, 1, 1, 0, 0),
                   Gene("sum", 0, 1, 0, 1, 0)), (2, 3))


def recall_witness():
    # Store first sensor when second sensor is +1; read old register.
    return ModularGenome((copy_graph(), copy_graph()), ((0, 1), (6, 7)),
                         ((0, 1), (0, 1)), (2, 3), 1)


def context_witness():
    # Context event has first sensor zero and second sensor +/-1.
    writer = Genome((Gene("sum", 0, 1, 0, 1, 0),
                     Gene("product", 1, 1, 1, 1, 0)), (2, 3))
    reader = Genome((Gene("product", 0, 1, 1, 1, 0),), (2, 2))
    return ModularGenome((writer, reader), ((0, 1), (6, 0)),
                         ((0, 1), (0, 1)), (2, 3), 1)


def hidden_witness():
    # Conditional mean from current noisy observation alone; no memory.
    return Genome((Gene("sum", 0, 1, .5, 0, 0),), (2, 2))


def score_task(task, suite, *, memory=True):
    if task == "cue_recall":
        m = ModularMind(recall_witness(), memory=memory)
    elif task == "context_switch":
        m = ModularMind(context_witness(), memory=memory)
    elif task == "hidden_signal":
        m = Mind(hidden_witness())
    else:
        raise ValueError("no constructive witness for this task")
    errors = []
    for ep in suite:
        if ep.task != task:
            continue
        m.reset()
        for x, target in zip(ep.inputs, ep.targets, strict=True):
            y, _ = m.step(x)
            if target is not None:
                errors.append((y - target)**2 / 4)
    if not errors:
        raise ValueError("empty task suite")
    return 1 - mean(errors)


def experiment():
    rows = []
    for seed in range(700, 712):
        suite = advanced_episodes(seed, 8, 24)
        rows.append({"seed": seed, **{task: score_task(task, suite) for task in
                                     ("cue_recall", "context_switch", "hidden_signal")},
                     "recall_no_memory": score_task("cue_recall", suite, memory=False),
                     "context_no_memory": score_task("context_switch", suite, memory=False)})
    return {"schema": 1, "type": "task-specific constructive witnesses, not evolved",
            "rows": rows, "means": {key: mean(r[key] for r in rows) for key in rows[0] if key != "seed"},
            "unresolved": ["interval witness", "single architecture solving all four tasks"]}


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
