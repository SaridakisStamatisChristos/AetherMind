"""Pure Python oracle and optional native episode simulation."""
from statistics import mean
from .advanced import TASKS
from .flexible import FlexibleMind

try:
    from . import _native
except ImportError:
    _native = None


def available():
    return _native is not None


def simulate(genome, inputs, backend="python"):
    inputs = tuple(tuple(x) for x in inputs)
    if len(inputs)>4096:
        raise ValueError("episode too long")
    if backend == "native":
        if _native is None:
            raise RuntimeError("native backend unavailable; build with AETHERMIND_NATIVE=1")
        return tuple(_native.simulate(genome.record(), inputs))
    if backend != "python":
        raise ValueError("unknown backend")
    mind = FlexibleMind(genome)
    return tuple(mind.step(x) for x in inputs)


def evaluate(genome, suite, backend="python"):
    errors = {t: [] for t in TASKS}
    confidence, correctness = [], []
    steps = 0
    for ep in suite:
        outputs = simulate(genome, ep.inputs, backend)
        steps += len(outputs)
        for (y,c), target in zip(outputs,ep.targets,strict=True):
            if target is not None:
                errors[ep.task].append((y-target)**2/4)
                correctness.append(float(abs(y-target)<=.5))
                confidence.append((c+1)/2)
    if any(not v for v in errors.values()):
        raise ValueError("incomplete suite")
    tasks = {t:1-mean(v) for t,v in errors.items()}
    return {"tasks":tasks,"mean":mean(tasks.values()),"accuracy":mean(correctness),
            "brier":mean((p-y)**2 for p,y in zip(confidence,correctness,strict=True)),
            "node_steps":steps*genome.cycles*sum(len(g.nodes) for g in genome.modules),
            "memory_slot_updates":steps*len(genome.writes)}
