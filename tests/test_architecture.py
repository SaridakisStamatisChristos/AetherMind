import os
from random import Random
import unittest
from aethermind.architecture import Architecture, create, resize, vary, reference_trace
from aethermind.genome import ADVANCED_OPS, genesis, Mind
from aethermind.modular import create as old_create, ModularMind
from aethermind.native_backend import NativeBackend


class ArchitectureTests(unittest.TestCase):
    def test_legacy_equivalence(self):
        rng = Random(21)
        xs = [(rng.uniform(-1,1),rng.uniform(-1,1)) for _ in range(30)]
        for _ in range(20):
            flat = genesis(rng, ops=ADVANCED_OPS)
            self.assertEqual(reference_trace(Architecture.from_flat(flat),xs), tuple(map(Mind(flat).step,xs)))
            mod = old_create(rng)
            self.assertEqual(reference_trace(Architecture.from_modular(mod),xs), tuple(map(ModularMind(mod).step,xs)))

    def test_resize_preserves_memory_channel(self):
        rng = Random(0)
        from dataclasses import replace
        g = replace(create(rng,2,2), routes=((6,7),(0,1)))
        h = resize(g,rng,3,2)
        self.assertEqual(h.routes[0], (8,9))
        self.assertEqual(resize(h,rng,2,2).routes[0],(6,7))

    def test_variable_topology_fuzz(self):
        rng = Random(91)
        g = create(rng)
        for i in range(400):
            g = vary(g,rng,donor=create(rng) if i%11==0 else None)
            self.assertEqual(g,Architecture.from_record(g.record()))
            self.assertTrue(all(-1<=v<=1 for row in reference_trace(g,[(1,-1)]*3) for v in row))

    @unittest.skipUnless(os.environ.get("AETHERMIND_TEST_NATIVE"), "native library not requested")
    def test_native_differential(self):
        native = NativeBackend(os.environ["AETHERMIND_TEST_NATIVE"])
        rng = Random(42)
        for modules in (1,2,4,8):
            for slots in (0,2,8):
                for cycles in (1,3,8):
                    g = create(rng,modules,slots,cycles)
                    for _ in range(5):
                        xs = [(rng.uniform(-1,1),rng.uniform(-1,1)) for _ in range(8)]
                        a,b = reference_trace(g,xs),native.trace(g,xs)
                        for x,y in zip(a,b,strict=True):
                            for p,q in zip(x,y,strict=True):
                                self.assertAlmostEqual(p,q,places=10)
                        g = vary(g,rng)
        with self.assertRaises(ValueError):
            native.trace(g,[(float("nan"),0)])

    @unittest.skipUnless(os.environ.get("AETHERMIND_TEST_NATIVE"), "native library not requested")
    def test_all_primitives_at_graph_limit(self):
        from aethermind.genome import Gene, Genome
        native=NativeBackend(os.environ["AETHERMIND_TEST_NATIVE"])
        for op in ADVANCED_OPS:
            g=Genome(tuple(Gene(op,i%34,(i+1)%34,.5,-.4,.1) for i in range(32)),(32,33))
            a=Architecture.from_flat(g)
            xs=[(.25,-.75),(-.5,1.)]*20
            for expected,actual in zip(reference_trace(a,xs),native.trace(a,xs),strict=True):
                for p,q in zip(expected,actual,strict=True):
                    self.assertAlmostEqual(p,q,places=12)
