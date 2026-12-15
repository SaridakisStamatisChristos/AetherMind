"""Variable-size bounded architecture; historical graph types remain unchanged."""
from dataclasses import dataclass, replace
from hashlib import sha256
from random import Random
from .genome import ADVANCED_OPS, Genome, Mind, clip, genesis, mutate, recombine
from .persistence import canonical

MAX_MODULES = 8
MAX_MEMORY = 8
MAX_CYCLES = 8


@dataclass(frozen=True)
class Architecture:
    modules: tuple
    routes: tuple
    writes: tuple
    outputs: tuple
    cycles: int = 1

    def __post_init__(self):
        if not isinstance(self.modules, tuple) or not 1 <= len(self.modules) <= MAX_MODULES:
            raise ValueError("invalid module count")
        if any(not isinstance(g, Genome) for g in self.modules):
            raise ValueError("invalid module")
        if not isinstance(self.writes, tuple) or len(self.writes) > MAX_MEMORY:
            raise ValueError("invalid memory count")
        n = 2 * len(self.modules)
        def pairs(rows, count, bound):
            return (isinstance(rows, tuple) and len(rows) == count and
                    all(isinstance(r, tuple) and len(r) == 2 and
                        all(type(i) is int and 0 <= i < bound for i in r) for r in rows))
        if not pairs(self.routes, len(self.modules), 2+n+len(self.writes)):
            raise ValueError("invalid routes")
        if not pairs(self.writes, len(self.writes), n) or not pairs((self.outputs,), 1, n):
            raise ValueError("invalid readout or writes")
        if type(self.cycles) is not int or not 1 <= self.cycles <= MAX_CYCLES:
            raise ValueError("invalid cycles")

    @classmethod
    def from_record(cls, data):
        return cls(tuple(Genome.from_record(g) for g in data["modules"]),
                   tuple(tuple(r) for r in data["routes"]), tuple(tuple(r) for r in data["writes"]),
                   tuple(data["outputs"]), data["cycles"])

    @classmethod
    def from_flat(cls, g):
        return cls((g,), ((0, 1),), (), (0, 1), 1)

    @classmethod
    def from_modular(cls, g):
        return cls(g.modules, g.routes, g.writes, g.outputs, g.cycles)

    def record(self):
        return {"modules": [g.record() for g in self.modules],
                "routes": [list(r) for r in self.routes], "writes": [list(r) for r in self.writes],
                "outputs": list(self.outputs), "cycles": self.cycles}

    @property
    def identity(self):
        return sha256(canonical(self.record())).hexdigest()

    @property
    def units_per_step(self):
        return self.cycles * sum(len(g.nodes) for g in self.modules) + len(self.writes)


def reference_trace(g, inputs):
    minds = [Mind(module) for module in g.modules]
    signals = (0.,) * (2 * len(minds))
    memory = (0.,) * len(g.writes)
    result = []
    for x in inputs:
        x = tuple(x)
        if len(x) != 2 or any(not -1 <= v <= 1 for v in x):
            raise ValueError("invalid sensory input")
        for _ in range(g.cycles):
            bus = x + signals + memory
            signals = tuple(v for m, r in zip(minds, g.routes, strict=True)
                            for v in m.step(tuple(bus[i] for i in r)))
        memory = tuple(clip((1-max(0., signals[gate]))*old + max(0., signals[gate])*signals[src])
                       for old, (src, gate) in zip(memory, g.writes, strict=True))
        result.append(tuple(signals[i] for i in g.outputs))
    return tuple(result)


def create(rng: Random, modules=2, slots=2, cycles=1):
    if (type(modules) is not int or not 1 <= modules <= MAX_MODULES or
            type(slots) is not int or not 0 <= slots <= MAX_MEMORY or
            type(cycles) is not int or not 1 <= cycles <= MAX_CYCLES):
        raise ValueError("invalid architecture size")
    n = 2*modules
    return Architecture(tuple(genesis(rng, 4, ops=ADVANCED_OPS) for _ in range(modules)),
                        tuple(tuple(rng.randrange(2+n+slots) for _ in range(2)) for _ in range(modules)),
                        tuple(tuple(rng.randrange(n) for _ in range(2)) for _ in range(slots)),
                        tuple(rng.randrange(n) for _ in range(2)), cycles)


def resize(g, rng, modules, slots):
    """Preserve surviving routes by semantic channel, not numeric position."""
    if (type(modules) is not int or not 1 <= modules <= MAX_MODULES or
            type(slots) is not int or not 0 <= slots <= MAX_MEMORY):
        raise ValueError("invalid architecture size")
    old_n, new_n = 2*len(g.modules), 2*modules
    def signal(i):
        return i if i < new_n else rng.randrange(new_n)
    def bus(i):
        if i < 2:
            return i
        if i < 2+old_n:
            return 2+signal(i-2)
        slot = i-2-old_n
        return 2+new_n+slot if slot < slots else rng.randrange(2+new_n+slots)
    graphs = g.modules[:modules] + tuple(genesis(rng, 4, ops=ADVANCED_OPS)
                                         for _ in range(max(0, modules-len(g.modules))))
    routes = tuple(tuple(bus(i) for i in r) for r in g.routes[:modules])
    routes += tuple(tuple(rng.randrange(2+new_n+slots) for _ in range(2))
                    for _ in range(modules-len(routes)))
    writes = tuple(tuple(signal(i) for i in r) for r in g.writes[:slots])
    writes += tuple(tuple(rng.randrange(new_n) for _ in range(2)) for _ in range(slots-len(writes)))
    return Architecture(graphs, routes, writes, tuple(signal(i) for i in g.outputs), g.cycles)


def vary(g, rng, *, flexible=True, donor=None):
    if donor is not None:
        i = rng.randrange(min(len(g.modules), len(donor.modules)))
        graphs = list(g.modules)
        graphs[i] = recombine(graphs[i], donor.modules[i], rng)
        return replace(g, modules=tuple(graphs))
    mode = rng.randrange(7 if flexible else 3)
    if mode == 0 or mode == 1:
        i = rng.randrange(len(g.modules))
        graphs = list(g.modules)
        graphs[i] = mutate(graphs[i], rng, "mixed" if mode == 0 else "parametric", ops=ADVANCED_OPS)
        return replace(g, modules=tuple(graphs))
    if mode == 2:
        i = rng.randrange(len(g.modules))
        routes = list(g.routes)
        r = list(routes[i])
        r[rng.randrange(2)] = rng.randrange(2+2*len(g.modules)+len(g.writes))
        routes[i] = tuple(r)
        return replace(g, routes=tuple(routes))
    if mode == 3:
        return resize(g, rng, max(1, min(MAX_MODULES, len(g.modules)+rng.choice((-1,1)))), len(g.writes))
    if mode == 4:
        return resize(g, rng, len(g.modules), max(0, min(MAX_MEMORY, len(g.writes)+rng.choice((-1,1)))))
    if mode == 5:
        return replace(g, cycles=max(1, min(MAX_CYCLES, g.cycles+rng.choice((-1,1)))))
    n = 2*len(g.modules)
    if g.writes and rng.random() < .5:
        writes = list(g.writes)
        i = rng.randrange(len(writes)); r = list(writes[i])
        r[rng.randrange(2)] = rng.randrange(n); writes[i] = tuple(r)
        return replace(g, writes=tuple(writes))
    out = list(g.outputs); out[rng.randrange(2)] = rng.randrange(n)
    return replace(g, outputs=tuple(out))
