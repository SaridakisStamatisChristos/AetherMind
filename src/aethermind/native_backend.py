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
    if lib.am_abi_version() != 2:
        raise ValueError("unsupported native ABI")
    fn = lib.am_trace
    fn.argtypes = [c_int]*4 + [POINTER(c_int), POINTER(c_int), POINTER(c_double),
                             POINTER(c_int), POINTER(c_int), c_size_t,
                             POINTER(c_double), POINTER(c_double)]
    fn.restype = c_int
    batch = lib.am_trace_batch
    batch.argtypes = [c_size_t,c_size_t] + [
        arg for typ in (c_int,c_int,c_int,c_double,c_int,c_int,c_int,c_double,c_double)
        for arg in (POINTER(typ),c_size_t)]
    batch.restype = c_int
    return fn,batch


def native_identity(path):
    p = Path(path).resolve(strict=True)
    return {"abi": 2, "sha256": sha256(p.read_bytes()).hexdigest()}


class NativeBackend:
    def __init__(self, path):
        p = str(Path(path).resolve(strict=True))
        self.identity = native_identity(p)
        self._fn,self._batch = _load(p, self.identity["sha256"])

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

    def trace_many(self, genomes, sequences):
        """One native call across candidates and reset-separated episodes."""
        gs=tuple(genomes)
        xs=tuple(tuple(tuple(x) for x in episode) for episode in sequences)
        if not 1<=len(gs)<=32 or not 1<=len(xs)<=512:
            raise ValueError("invalid batch dimensions")
        if any(not ep or any(len(x)!=2 or any(not -1<=v<=1 for v in x) for x in ep) for ep in xs):
            raise ValueError("invalid sensory sequence")
        steps=sum(map(len,xs))
        if steps*len(gs)>MAX_STEPS:
            raise ValueError("batch output exceeds limit")
        headers,specs,genes,coeff,writes,outputs=[],[],[],[],[],[]
        for g in gs:
            s,j,w=[],[],[]
            for graph,r in zip(g.modules,g.routes,strict=True):
                s.extend((len(graph.nodes),*graph.outputs,*r))
                for node in graph.nodes:
                    j.extend((ADVANCED_OPS.index(node.op),node.a,node.b))
                    w.extend((node.wa,node.wb,node.bias))
            headers.extend((len(g.modules),len(g.writes),g.cycles,len(j)//3))
            specs.extend(s+[0]*(40-len(s)))
            genes.extend(j+[0]*(768-len(j)))
            coeff.extend(w+[0.]*(768-len(w)))
            a=[v for r in g.writes for v in r]
            writes.extend(a+[0]*(16-len(a)))
            outputs.extend(g.outputs)
        arrays=[]
        for typ,values in ((c_int,headers),(c_int,specs),(c_int,genes),(c_double,coeff),
                           (c_int,writes),(c_int,outputs),(c_int,[len(ep) for ep in xs]),
                           (c_double,[v for ep in xs for x in ep for v in x])):
            arrays.append((typ*len(values))(*values))
        out=(c_double*(2*len(gs)*steps))()
        arrays.append(out)
        status=self._batch(len(gs),len(xs),*(v for a in arrays for v in (a,len(a))))
        if status:
            raise ValueError(f"native batch rejected input: {status}")
        result=[]
        offset=0
        for _ in gs:
            episodes=[]
            for ep in xs:
                episodes.append(tuple((out[i],out[i+1]) for i in range(offset,offset+2*len(ep),2)))
                offset+=2*len(ep)
            result.append(tuple(episodes))
        return tuple(result)
