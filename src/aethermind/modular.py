"""Evolvable modular recurrent architecture, with a bounded memory bus.

No task labels or targets enter the runtime. Modules read a common snapshot
on every internal cycle; memory commits only once per sensory step.
"""
from dataclasses import dataclass, replace
from hashlib import sha256
from random import Random
from .genome import ADVANCED_OPS, Genome, Mind, clip, genesis, mutate, recombine
from .persistence import canonical

MODULES = 2
SLOTS = 2
BUS_SIZE = 8  # sensors, four module outputs, two external memory slots


@dataclass(frozen=True)
class ModularGenome:
    modules: tuple
    routes: tuple
    writes: tuple
    outputs: tuple
    cycles: int

    def __post_init__(self):
        if not isinstance(self.modules, tuple) or len(self.modules) != MODULES or any(
                not isinstance(g, Genome) for g in self.modules):
            raise ValueError("two graph modules required")
        if not isinstance(self.routes, tuple) or len(self.routes) != MODULES or any(
                not isinstance(r, tuple) or len(r) != 2 or any(
                    type(i) is not int or not 0 <= i < BUS_SIZE for i in r) for r in self.routes):
            raise ValueError("invalid input routing")
        if not isinstance(self.writes, tuple) or len(self.writes) != SLOTS or any(
                not isinstance(r, tuple) or len(r) != 2 or any(
                    type(i) is not int or not 0 <= i < 4 for i in r) for r in self.writes):
            raise ValueError("invalid memory write routes")
        if not isinstance(self.outputs, tuple) or len(self.outputs) != 2 or any(
                type(i) is not int or not 0 <= i < 4 for i in self.outputs):
            raise ValueError("invalid readout")
        if type(self.cycles) is not int or not 1 <= self.cycles <= 3:
            raise ValueError("invalid internal cycle count")

    def record(self):
        return {"modules": [g.record() for g in self.modules],
                "routes": [list(r) for r in self.routes],
                "writes": [list(r) for r in self.writes],
                "outputs": list(self.outputs), "cycles": self.cycles}

    @classmethod
    def from_record(cls, data):
        return cls(tuple(Genome.from_record(g) for g in data["modules"]),
                   tuple(tuple(r) for r in data["routes"]),
                   tuple(tuple(r) for r in data["writes"]),
                   tuple(data["outputs"]), data["cycles"])

    @property
    def identity(self):
        return sha256(canonical(self.record())).hexdigest()


class ModularMind:
    def __init__(self, genome, *, memory=True, single_cycle=False):
        self.genome = genome
        self.memory_enabled = memory
        self.cycles = 1 if single_cycle else genome.cycles
        self.minds = tuple(Mind(g) for g in genome.modules)
        self.reset()

    def reset(self):
        for m in self.minds:
            m.reset()
        self.memory = (0.,) * SLOTS
        self.signals = (0.,) * 4

    def step(self, inputs):
        inputs = tuple(inputs)
        if len(inputs) != 2 or any(not -1 <= x <= 1 for x in inputs):
            raise ValueError("expected two bounded sensory inputs")
        for _ in range(self.cycles):
            bus = inputs + self.signals + self.memory
            self.signals = tuple(v for m, route in zip(self.minds, self.genome.routes, strict=True)
                                 for v in m.step(tuple(bus[i] for i in route)))
        if self.memory_enabled:
            nxt = []
            for old, (source, gate) in zip(self.memory, self.genome.writes, strict=True):
                # Signed gate: positive values open a write; negative close it.
                p = max(0., self.signals[gate])
                nxt.append(clip((1 - p) * old + p * self.signals[source]))
            self.memory = tuple(nxt)
        return tuple(self.signals[i] for i in self.genome.outputs)


def create(rng: Random):
    return ModularGenome(tuple(genesis(rng, 4, ops=ADVANCED_OPS) for _ in range(MODULES)),
                         tuple(tuple(rng.randrange(BUS_SIZE) for _ in range(2))
                               for _ in range(MODULES)),
                         tuple(tuple(rng.randrange(4) for _ in range(2)) for _ in range(SLOTS)),
                         tuple(rng.randrange(4) for _ in range(2)), rng.randint(1, 3))


def _change_pair(pairs, rng, bound):
    rows = [list(r) for r in pairs]
    rows[rng.randrange(len(rows))][rng.randrange(2)] = rng.randrange(bound)
    return tuple(tuple(r) for r in rows)


def vary(parent, rng, donor=None):
    if donor is not None:
        i = rng.randrange(MODULES)
        modules = list(parent.modules)
        modules[i] = recombine(modules[i], donor.modules[i], rng)
        routes = list(parent.routes)
        routes[i] = donor.routes[i]
        return replace(parent, modules=tuple(modules), routes=tuple(routes))
    mode = rng.randrange(7)
    if mode < 3:
        i = rng.randrange(MODULES)
        modules = list(parent.modules)
        modules[i] = mutate(modules[i], rng, ("mixed", "structural", "parametric")[mode],
                            ops=ADVANCED_OPS)
        return replace(parent, modules=tuple(modules))
    if mode == 3:
        return replace(parent, routes=_change_pair(parent.routes, rng, BUS_SIZE))
    if mode == 4:
        return replace(parent, writes=_change_pair(parent.writes, rng, 4))
    if mode == 5:
        outputs = list(parent.outputs)
        outputs[rng.randrange(2)] = rng.randrange(4)
        return replace(parent, outputs=tuple(outputs))
    return replace(parent, cycles=rng.randint(1, 3))
