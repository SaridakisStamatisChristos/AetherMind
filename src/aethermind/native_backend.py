"""Explicit opt-in native batch execution via a small, versioned C ABI."""
from ctypes import CDLL, POINTER, c_int, c_double, c_size_t
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from .genome import ADVANCED_OPS

MAX_STEPS = 1048576


@lru_cache(maxsize=8)
def _load(path, digest):
    lib = CDLL(path)
    lib.am_abi_version.argtypes = []
    lib.am_abi_version.restype = c_int
    if lib.am_abi_version() != 1:
        raise ValueError("unsupported native ABI")
    fn = lib.am_trace
    fn.argtypes = [c_int]*4 + [POINTER(c_int), POINTER(c_int), POINTER(c_double),
                             POINTER(c_int), POINTER(c_int), c_size_t,
                             POINTER(c_double), POINTER(c_double)]
    fn.restype = c_int
    return fn


def native_identity(path):
    p = Path(path).resolve(strict=True)
    return {"abi": 1, "sha256": sha256(p.read_bytes()).hexdigest()}


class NativeBackend:
    def __init__(self, path):
        p = str(Path(path).resolve(strict=True))
        self.identity = native_identity(p)
        self._fn = _load(p, self.identity["sha256"])

    def trace(self, g, inputs):
        xs = tuple(tuple(x) for x in inputs)
        if not 1 <= len(xs) <= MAX_STEPS or any(len(x) != 2 or any(not -1 <= v <= 1 for v in x) for x in xs):
            raise ValueError("invalid sensory sequence")
        specs, genes, coeff = [], [], []
        for graph, r in zip(g.modules, g.routes, strict=True):
            specs.extend((len(graph.nodes), *graph.outputs, *r))
            for node in graph.nodes:
                genes.extend((ADVANCED_OPS.index(node.op), node.a, node.b))
                coeff.extend((node.wa, node.wb, node.bias))
        def ints(values):
            return (c_int*max(1,len(values)))(*values)
        def doubles(values):
            return (c_double*len(values))(*values)
        out = (c_double*(2*len(xs)))()
        code = self._fn(len(g.modules), len(g.writes), g.cycles, len(genes)//3,
                        ints(specs), ints(genes), doubles(coeff),
                        ints([i for r in g.writes for i in r]), ints(g.outputs), len(xs),
                        doubles([v for x in xs for v in x]), out)
        if code:
            raise ValueError(f"native kernel rejected input: {code}")
        return tuple((out[i], out[i+1]) for i in range(0,len(out),2))
