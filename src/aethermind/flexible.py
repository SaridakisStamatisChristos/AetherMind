"""Bounded variable-size modular genomes and the reference execution engine."""
from dataclasses import dataclass, replace
from hashlib import sha256
from random import Random
from .genome import ADVANCED_OPS, Genome, Mind, clip, genesis, mutate, recombine
from .persistence import canonical

MAX_MODULES = 8
MAX_SLOTS = 8
MAX_CYCLES = 8


@dataclass(frozen=True)
class FlexibleGenome:
    modules: tuple
    routes: tuple
    writes: tuple
    outputs: tuple
    cycles: int

    def __post_init__(self):
        if not isinstance(self.modules, tuple) or not 1 <= len(self.modules) <= MAX_MODULES:
            raise ValueError("invalid module count")
        if any(not isinstance(g, Genome) for g in self.modules):
            raise ValueError("invalid module")
        if not isinstance(self.writes, tuple) or len(self.writes) > MAX_SLOTS:
            raise ValueError("invalid memory count")
        signals = 2 * len(self.modules)
        bus = 2 + signals + len(self.writes)
        def pair(x, bound):
            return isinstance(x, tuple) and len(x) == 2 and all(
                type(i) is int and 0 <= i < bound for i in x)
        if (not isinstance(self.routes, tuple) or len(self.routes) != len(self.modules)
                or any(not pair(r, bus) for r in self.routes)
                or any(not pair(w, signals) for w in self.writes)
                or not pair(self.outputs, signals)):
            raise ValueError("invalid routing")
        if type(self.cycles) is not int or not 1 <= self.cycles <= MAX_CYCLES:
            raise ValueError("invalid cycles")

    def record(self):
        return {"modules": [g.record() for g in self.modules],
                "routes": [list(r) for r in self.routes],
                "writes": [list(r) for r in self.writes],
                "outputs": list(self.outputs), "cycles": self.cycles}

    @classmethod
    def from_record(cls, record):
        return cls(tuple(Genome.from_record(g) for g in record["modules"]),
                   tuple(tuple(r) for r in record["routes"]),
                   tuple(tuple(r) for r in record["writes"]),
                   tuple(record["outputs"]), record["cycles"])

    @property
    def identity(self):
        return sha256(canonical(self.record())).hexdigest()


class FlexibleMind:
    def __init__(self, genome):
        self.genome = genome
        self.minds = tuple(Mind(g) for g in genome.modules)
        self.reset()

    def reset(self):
        for m in self.minds:
            m.reset()
        self.signals = (0.,) * (2 * len(self.minds))
        self.memory = (0.,) * len(self.genome.writes)

    def step(self, inputs):
        x = tuple(inputs)
        if len(x) != 2 or any(not -1 <= v <= 1 for v in x):
            raise ValueError("expected two bounded sensory inputs")
        for _ in range(self.genome.cycles):
            bus = x + self.signals + self.memory
            self.signals = tuple(v for m, r in zip(self.minds, self.genome.routes, strict=True)
                                 for v in m.step(tuple(bus[i] for i in r)))
        self.memory = tuple(clip((1-max(0., self.signals[g]))*old +
                                 max(0., self.signals[g])*self.signals[s])
                            for old, (s,g) in zip(self.memory, self.genome.writes, strict=True))
        return tuple(self.signals[i] for i in self.genome.outputs)


def create(rng: Random, profile="flexible"):
    if profile == "flat":
        return FlexibleGenome((genesis(rng, ops=ADVANCED_OPS),), ((0,1),), (), (0,1), 1)
    if profile not in ("modular", "flexible"):
        raise ValueError("unknown architecture profile")
    n, slots = (2,2) if profile == "modular" else (rng.randint(1,3), rng.randint(0,3))
    return FlexibleGenome(tuple(genesis(rng, ops=ADVANCED_OPS) for _ in range(n)),
                          tuple(tuple(rng.randrange(2+2*n+slots) for _ in range(2)) for _ in range(n)),
                          tuple(tuple(rng.randrange(2*n) for _ in range(2)) for _ in range(slots)),
                          tuple(rng.randrange(2*n) for _ in range(2)), rng.randint(1,3))


def resize(parent, rng, modules, slots):
    """Resize at the tail; preserve surviving semantic channel identities."""
    old_n, old_s = len(parent.modules), len(parent.writes)
    if not 1 <= modules <= MAX_MODULES or not 0 <= slots <= MAX_SLOTS:
        raise ValueError("resize bounds")
    def signal(i):
        return i % (2*modules)
    def route(i):
        if i < 2:
            return i
        if i < 2+2*old_n:
            return 2 + signal(i-2)
        j = i-2-2*old_n
        return 2+2*modules+j if j < slots else 0
    gs = parent.modules[:modules] + tuple(genesis(rng, ops=ADVANCED_OPS)
                                          for _ in range(max(0,modules-old_n)))
    routes = tuple(tuple(route(i) for i in r) for r in parent.routes[:modules])
    routes += tuple(tuple(rng.randrange(2+2*modules+slots) for _ in range(2))
                    for _ in range(max(0,modules-old_n)))
    writes = tuple(tuple(signal(i) for i in w) for w in parent.writes[:slots])
    writes += tuple(tuple(rng.randrange(2*modules) for _ in range(2))
                    for _ in range(max(0,slots-old_s)))
    return FlexibleGenome(gs,routes,writes,tuple(signal(i) for i in parent.outputs),parent.cycles)


def vary(parent, rng, profile="flexible", donor=None):
    if profile not in ("flat","modular","flexible"):
        raise ValueError("unknown profile")
    n,s = len(parent.modules),len(parent.writes)
    i = rng.randrange(n)
    if donor is not None:
        gs = list(parent.modules)
        gs[i] = recombine(gs[i], donor.modules[i % len(donor.modules)], rng)
        return replace(parent, modules=tuple(gs))
    mode = rng.randrange(3 if profile == "flat" else 10 if profile == "flexible" else 7)
    if mode < 3:
        gs = list(parent.modules)
        gs[i] = mutate(gs[i],rng,("mixed","structural","parametric")[mode],ops=ADVANCED_OPS)
        return replace(parent,modules=tuple(gs))
    if mode == 3:
        routes = list(parent.routes)
        r = list(routes[i]); r[rng.randrange(2)] = rng.randrange(2+2*n+s)
        routes[i] = tuple(r)
        return replace(parent,routes=tuple(routes))
    if mode == 4 and s:
        writes = list(parent.writes)
        j = rng.randrange(s); w = list(writes[j]); w[rng.randrange(2)] = rng.randrange(2*n)
        writes[j] = tuple(w)
        return replace(parent,writes=tuple(writes))
    if mode == 5:
        out = list(parent.outputs); out[rng.randrange(2)] = rng.randrange(2*n)
        return replace(parent,outputs=tuple(out))
    if mode == 7:
        return resize(parent,rng,max(1,min(MAX_MODULES,n+rng.choice((-1,1)))),s)
    if mode == 8:
        return resize(parent,rng,n,max(0,min(MAX_SLOTS,s+rng.choice((-1,1)))))
    return replace(parent,cycles=rng.randint(1,MAX_CYCLES if profile=="flexible" else 3))
