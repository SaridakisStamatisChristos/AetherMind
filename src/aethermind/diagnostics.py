"""Task-aware positive controls, isolated from the evolved architecture search.

These references intentionally know the task rules and observation model. They
never receive scored targets as inputs and are not matched-budget competitors.
"""
import json
from statistics import mean
from .advanced import TASKS, advanced_episodes


def reference_predictions(inputs):
    """Infer task from the initial sensory cue; return one prediction per step."""
    if not inputs:
        raise ValueError("empty episode")
    cues = {-.75: "cue_recall", -.25: "context_switch",
            .25: "interval", .75: "hidden_signal"}
    a, b = inputs[0]
    if a != 0 or b not in cues:
        raise ValueError("unrecognized task cue")
    task = cues[b]
    stored, age, posterior = 0., 0, .5
    output = [0.]
    for a, b in inputs[1:]:
        if task == "cue_recall":
            if b == 1:
                stored = a
            y = stored
        elif task == "context_switch":
            if a == 0:
                stored = b
            y = stored * a
        elif task == "interval":
            age = 0 if a == 1 else age + 1
            y = 1 if age >= 3 else -1
        else:
            # At each step latent is resampled uniformly with probability .15.
            prior = .85 * posterior + .075
            like_plus = .75 if a == 1 else .25
            like_minus = 1 - like_plus
            posterior = prior * like_plus / (prior * like_plus + (1 - prior) * like_minus)
            y = 2 * posterior - 1
        output.append(y)
    return tuple(output)


def positive_control(suite):
    errors = {task: [] for task in TASKS}
    for episode in suite:
        predictions = reference_predictions(episode.inputs)
        for y, target in zip(predictions, episode.targets, strict=True):
            if target is not None:
                errors[episode.task].append((y - target) ** 2 / 4)
    if any(not v for v in errors.values()):
        raise ValueError("incomplete control suite")
    scores = {task: 1 - mean(v) for task, v in errors.items()}
    return {"tasks": scores, "mean": mean(scores.values())}


def main():
    # Separate diagnostic seeds; never used for search selection.
    rows = [{"seed": seed, **positive_control(advanced_episodes(seed, 8, 24))}
            for seed in range(600, 612)]
    summary = {task: mean(row["tasks"][task] for row in rows) for task in TASKS}
    print(json.dumps({"schema": 1, "control": "task-aware reference",
                      "rows": rows, "task_means": summary,
                      "mean": mean(summary.values())}, indent=2))


if __name__ == "__main__":
    main()
