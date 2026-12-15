import math
from contextlib import closing
from pathlib import Path
from random import Random
import sqlite3
import tempfile
import unittest
from aethermind import accelerated
from aethermind.advanced import advanced_episodes
from aethermind.flexible import FlexibleGenome, FlexibleMind, create, resize, vary
from aethermind.fast_search import SearchConfig, run, read_config
from aethermind.genome import ADVANCED_OPS, Gene, Genome
from aethermind.modular import ModularMind, create as old_create


class FlexibleTests(unittest.TestCase):
    def test_legacy_modular_equivalence(self):
        rng=Random(81)
        for _ in range(20):
            old=old_create(rng)
            a,b=ModularMind(old),FlexibleMind(FlexibleGenome.from_record(old.record()))
            for _ in range(30):
                x=(rng.uniform(-1,1),rng.uniform(-1,1))
                self.assertEqual(a.step(x),b.step(x))

    def test_resize_preserves_surviving_memory_channel(self):
        g=FlexibleGenome((Genome((Gene("sum",0,1,1,0,0),),(2,2)),),((4,0),),((0,1),),(0,1),1)
        h=resize(g,Random(1),2,1)
        self.assertEqual(h.routes[0],(6,0))
        self.assertEqual(resize(h,Random(2),1,1).routes[0],g.routes[0])
        self.assertEqual(resize(h,Random(2),1,0).routes[0],(0,0))

    def test_mutation_fuzz(self):
        rng=Random(123)
        for profile in ("flat","modular","flexible"):
            g=create(rng,profile)
            for i in range(300):
                g=vary(g,rng,profile,create(rng,profile) if i%7==0 else None)
                self.assertEqual(FlexibleGenome.from_record(g.record()),g)
                self.assertTrue(all(-1<=v<=1 for v in FlexibleMind(g).step((.5,-1))))
                if profile=="flat":
                    self.assertEqual((len(g.modules),len(g.writes),g.cycles),(1,0,1))
                if profile=="modular":
                    self.assertEqual((len(g.modules),len(g.writes)),(2,2))

    @unittest.skipUnless(accelerated.available(),"optional native backend")
    def test_native_all_primitives_and_random_graphs(self):
        rng=Random(112)
        xs=tuple((rng.uniform(-1,1),rng.uniform(-1,1)) for _ in range(20))
        for op in ADVANCED_OPS:
            g=FlexibleGenome((Genome((Gene(op,0,2,.8,-.4,.15),),(2,2)),),((0,1),),(),(0,1),1)
            for a,b in zip(accelerated.simulate(g,xs),accelerated.simulate(g,xs,"native"),strict=True):
                for x,y in zip(a,b,strict=True):
                    self.assertAlmostEqual(x,y,places=11)
        g=create(rng)
        for i in range(150):
            g=vary(g,rng,donor=create(rng) if i%5==0 else None)
            for a,b in zip(accelerated.simulate(g,xs),accelerated.simulate(g,xs,"native"),strict=True):
                for x,y in zip(a,b,strict=True):
                    self.assertTrue(math.isclose(x,y,abs_tol=1e-8,rel_tol=1e-8),(i,x,y))

    @unittest.skipUnless(accelerated.available(),"optional native backend")
    def test_native_invalid_records(self):
        g=create(Random(1)).record()
        g["routes"][0][0]=9999
        with self.assertRaises(ValueError):
            accelerated._native.simulate(g,[(0,0)])
        g=create(Random(2)).record()
        with self.assertRaises(ValueError):
            accelerated._native.simulate(g,[(float("nan"),0)])


class LedgerTests(unittest.TestCase):
    def test_candidate_resume_and_parallel_determinism(self):
        cfg=SearchConfig(1000,4,3,1,8)
        with tempfile.TemporaryDirectory() as d:
            a,b=Path(d)/"a.db",Path(d)/"b.db"
            expected=run(a,cfg)
            partial=run(b,cfg,workers=2,stop_after=5)
            self.assertEqual(partial["candidates"],5)
            self.assertEqual(read_config(b),cfg)
            self.assertEqual(run(b,cfg,workers=2),expected)
            self.assertEqual(run(b,cfg,verify_only=True),expected)

    def test_every_candidate_boundary(self):
        cfg=SearchConfig(1001,4,2,1,8)
        with tempfile.TemporaryDirectory() as d:
            a,b=Path(d)/"a.db",Path(d)/"b.db"
            expected=run(a,cfg)
            for boundary in range(1,9):
                self.assertEqual(run(b,cfg,stop_after=boundary)["candidates"],boundary)
            self.assertEqual(run(b,cfg),expected)

    def test_tamper_and_incompatible_runtime(self):
        cfg=SearchConfig(1002,4,2,1,8)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"test.db"
            run(p,cfg,stop_after=2)
            with self.assertRaises(ValueError):
                run(p,SearchConfig(999,4,2,1,8))
            with closing(sqlite3.connect(p)) as db, db:
                db.execute("UPDATE candidates SET digest='fake' WHERE seq=0")
            with self.assertRaisesRegex(ValueError,"checksum"):
                run(p,cfg,verify_only=True)

    @unittest.skipUnless(accelerated.available(),"optional native backend")
    def test_native_resume(self):
        cfg=SearchConfig(1003,4,2,1,8,backend="native")
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"native.db"
            run(p,cfg,stop_after=3)
            self.assertEqual(run(p,cfg,workers=2),run(p,cfg,verify_only=True))

    def test_single_record_checksum(self):
        cfg=SearchConfig(1004,4,2,1,8)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"one.db"
            run(p,cfg,stop_after=1)
            with closing(sqlite3.connect(p)) as db, db:
                db.execute("UPDATE candidates SET digest='fake' WHERE seq=0")
            with self.assertRaisesRegex(ValueError,"checksum"):
                run(p,cfg,verify_only=True)
