"""Immutable graph genomes and bounded, synchronous recurrent execution."""
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from random import Random

OPS = ("tanh", "sum", "product", "gate", "leak", "oscillator")
ADVANCED_OPS = OPS + ("attention", "accumulate", "selfread", "delta")
INPUTS = 2
MAX_NODES = 32


@dataclass(frozen=True, slots=True)
class Gene:
    op: str
    a: int
    b: int
    wa: float
    wb: float
    bias: float

    def __post_init__(self):
        if self.op not in ADVANCED_OPS:
            raise ValueError("unknown primitive")
        if type(self.a) is not int or type(self.b) is not int:
            raise ValueError("sources must be integer indices")
        if not all(math.isfinite(x) and abs(x) <= 4 for x in
                   (self.wa, self.wb, self.bias)):
            raise ValueError("invalid coefficient")


@dataclass(frozen=True, slots=True)
class Genome:
    nodes: tuple[Gene, ...]
    outputs: tuple[int, int]

    def __post_init__(self):
        if not isinstance(self.nodes, tuple) or not 1 <= len(self.nodes) <= MAX_NODES:
            raise ValueError("invalid node count")
        n = len(self.nodes) + INPUTS
        if not isinstance(self.outputs, tuple) or len(self.outputs) != 2:
            raise ValueError("expected two output indices")
        if any(not isinstance(g, Gene) for g in self.nodes):
            raise ValueError("expected genes")
        if any(not 0 <= i < n for g in self.nodes for i in (g.a, g.b)):
            raise ValueError("invalid edge")
        if any(type(i) is not int or not INPUTS <= i < n for i in self.outputs):
            raise ValueError("invalid output")

    def record(self):
        return {"nodes": [[g.op, g.a, g.b, g.wa, g.wb, g.bias] for g in self.nodes],
                "outputs": list(self.outputs)}

    @classmethod
    def from_record(cls, data):
        return cls(tuple(Gene(*g) for g in data["nodes"]), tuple(data["outputs"]))

    @property
    def identity(self):
        return sha256(json.dumps(self.record(), sort_keys=True,
                                 separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def clip(x):
    return max(-1.0, min(1.0, x))


class Mind:
    """All recurrent edges read the previous state; no hidden external state."""
    def __init__(self, genome: Genome):
        self.genome = genome
        self.reset()

    def reset(self):
        self.state = (0.0,) * len(self.genome.nodes)

    def step(self, inputs):
        inputs = tuple(inputs)
        if len(inputs) != INPUTS or any(not math.isfinite(x) or abs(x) > 1 for x in inputs):
            raise ValueError("expected two finite bounded inputs")
        previous = inputs + self.state
        nxt = []
        for i, g in enumerate(self.genome.nodes):
            a, b = previous[g.a] * g.wa, previous[g.b] * g.wb
            z = a + b + g.bias
            match g.op:
                case "tanh": v = math.tanh(z)
                case "sum": v = z
                case "product": v = a * b + g.bias
                case "gate": v = math.tanh(a) * (1 + math.tanh(b + g.bias)) / 2
                case "leak":
                    p = (1 + math.tanh(g.bias)) / 2
                    v = p * self.state[i] + (1 - p) * math.tanh(a + b)
                case "oscillator": v = math.sin(z)
                case "attention":
                    p = (1 + math.tanh(self.state[i] + g.bias)) / 2
                    v = p * math.tanh(a) + (1 - p) * math.tanh(b)
                case "accumulate":
                    v = self.state[i] + math.tanh(a + g.bias) * (1 + math.tanh(b)) / 2
                case "selfread":
                    y, c = (self.state[j - INPUTS] for j in self.genome.outputs)
                    v = math.tanh(g.wa * y + g.wb * c + g.bias)
                case "delta":
                    v = math.tanh(z - self.state[i])
                case _: raise AssertionError("validated op")
            nxt.append(clip(v))
        self.state = tuple(nxt)
        return tuple(self.state[i - INPUTS] for i in self.genome.outputs)


def random_gene(rng: Random, n: int, ops=OPS):
    return Gene(rng.choice(ops), rng.randrange(n), rng.randrange(n),
                *(rng.uniform(-2, 2) for _ in range(3)))


def genesis(rng: Random, n=4, *, ops=OPS):
    if not 1 <= n <= MAX_NODES:
        raise ValueError("invalid node count")
    return Genome(tuple(random_gene(rng, n + INPUTS, ops) for _ in range(n)),
                  tuple(rng.randrange(INPUTS, n + INPUTS) for _ in range(2)))


def mutate(parent: Genome, rng: Random, strategy="mixed", *, ops=OPS):
    nodes, outputs = list(parent.nodes), list(parent.outputs)
    n = len(nodes) + INPUTS
    modes = {"mixed": ("grow", "rewire", "perturb", "output", "shrink"),
             "structural": ("grow", "rewire", "output", "shrink"),
             "parametric": ("perturb",)}
    mode = rng.choice(modes[strategy])
    i = rng.randrange(len(nodes))
    g = nodes[i]
    if mode == "grow" and len(nodes) < MAX_NODES:
        nodes.append(random_gene(rng, n + 1, ops))
        outputs[rng.randrange(2)] = n
    elif mode == "shrink" and len(nodes) > 1:
        removed = i + INPUTS
        nodes.pop(i)
        def fix(j):
            return rng.randrange(n - 1) if j == removed else j - (j > removed)
        nodes = [Gene(k.op, fix(k.a), fix(k.b), k.wa, k.wb, k.bias) for k in nodes]
        outputs = [rng.randrange(INPUTS, n - 1) if j == removed else j - (j > removed)
                   for j in outputs]
    elif mode == "rewire":
        nodes[i] = random_gene(rng, n, ops)
    elif mode == "output":
        outputs[rng.randrange(2)] = rng.randrange(INPUTS, n)
    else:
        vals = [g.wa, g.wb, g.bias]
        j = rng.randrange(3)
        vals[j] = max(-4., min(4., vals[j] + rng.gauss(0, .35)))
        nodes[i] = Gene(g.op, g.a, g.b, *vals)
    return Genome(tuple(nodes), tuple(outputs))


def recombine(a: Genome, b: Genome, rng: Random):
    """Replace a homologous prefix subset; remap donor references into recipient."""
    nodes = list(a.nodes)
    n = len(nodes) + INPUTS
    for i in range(min(len(a.nodes), len(b.nodes))):
        if rng.random() < .5:
            g = b.nodes[i]
            def remap(j):
                return j if j < n else INPUTS + (j - INPUTS) % len(nodes)
            nodes[i] = Gene(g.op, remap(g.a), remap(g.b), g.wa, g.wb, g.bias)
    return Genome(tuple(nodes), a.outputs)
