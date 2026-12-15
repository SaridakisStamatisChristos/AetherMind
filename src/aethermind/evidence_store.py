"""Single-writer transactional, content-addressed search journal."""
import json
import sqlite3
import zlib
from hashlib import sha256
from pathlib import Path
from .architecture import Architecture
from .persistence import canonical


def pack(value):
    raw = canonical(value)
    return zlib.compress(raw), sha256(raw).hexdigest()


def unpack(blob, digest):
    raw = zlib.decompress(blob)
    if sha256(raw).hexdigest() != digest:
        raise ValueError("journal checksum mismatch")
    value = json.loads(raw)
    if canonical(value) != raw:
        raise ValueError("noncanonical journal record")
    return value


class Journal:
    def __init__(self, path, metadata):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, timeout=30)
        try:
            self.db.execute("PRAGMA foreign_keys=ON")
            self.db.execute("PRAGMA journal_mode=WAL")
            self.db.execute("PRAGMA synchronous=FULL")
            with self.db:
                self.db.execute("CREATE TABLE IF NOT EXISTS meta (id INTEGER PRIMARY KEY CHECK(id=1), body BLOB NOT NULL, digest TEXT NOT NULL)")
                self.db.execute("CREATE TABLE IF NOT EXISTS genomes (id TEXT PRIMARY KEY, body BLOB NOT NULL, digest TEXT NOT NULL)")
                self.db.execute("""CREATE TABLE IF NOT EXISTS candidates (
                    ordinal INTEGER PRIMARY KEY CHECK(ordinal>=0),
                    generation INTEGER NOT NULL CHECK(generation>=0),
                    genome TEXT NOT NULL REFERENCES genomes(id),
                    parents TEXT NOT NULL, operator TEXT NOT NULL,
                    metrics BLOB, metrics_digest TEXT,
                    CHECK((metrics IS NULL)=(metrics_digest IS NULL)))""")
                row = self.db.execute("SELECT body,digest FROM meta WHERE id=1").fetchone()
                if row is None:
                    self.db.execute("INSERT INTO meta VALUES (1,?,?)", pack(metadata))
                elif unpack(*row) != metadata:
                    raise ValueError("incompatible search journal")
        except BaseException:
            self.db.close()
            raise

    def close(self):
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def count(self):
        return self.db.execute("SELECT count(metrics) FROM candidates").fetchone()[0]

    def iter_rows(self, generation=None):
        query = """SELECT c.ordinal,c.generation,c.genome,c.parents,c.operator,c.metrics,
                   c.metrics_digest,g.body,g.digest FROM candidates c JOIN genomes g ON g.id=c.genome"""
        args = ()
        if generation is not None:
            query += " WHERE c.generation=?"
            args = (generation,)
        query += " ORDER BY c.ordinal"
        for ordinal, gen, identity, parents, op, metrics, md, body, gd in self.db.execute(query,args):
            record = unpack(body,gd)
            if Architecture.from_record(record).identity != identity:
                raise ValueError("journal genome identity mismatch")
            yield {"ordinal":ordinal,"generation":gen,"id":identity,"genome":record,
                           "parents":json.loads(parents),"operator":op,
                           "metrics":None if metrics is None else unpack(metrics,md)}

    def rows(self, generation=None):
        return list(self.iter_rows(generation))

    def proposal_count(self):
        return self.db.execute("SELECT count(*) FROM candidates").fetchone()[0]

    def unique_count(self):
        return self.db.execute("SELECT count(DISTINCT genome) FROM candidates WHERE metrics IS NOT NULL").fetchone()[0]

    def stage(self, generation, proposals):
        """Persist a complete generation's proposals atomically before evaluation."""
        existing = self.rows(generation)
        expected = [{**r,"metrics":None} for r in proposals]
        if existing:
            if [{**r,"metrics":None} for r in existing] != expected:
                raise ValueError("journal proposal mismatch")
            return
        with self.db:
            for row in proposals:
                body,digest = pack(row["genome"])
                self.db.execute("INSERT OR IGNORE INTO genomes VALUES (?,?,?)",(row["id"],body,digest))
                saved = self.db.execute("SELECT body,digest FROM genomes WHERE id=?",(row["id"],)).fetchone()
                if unpack(*saved) != row["genome"]:
                    raise ValueError("genome hash collision")
                self.db.execute("INSERT INTO candidates VALUES (?,?,?,?,?,NULL,NULL)",
                                (row["ordinal"],generation,row["id"],canonical(row["parents"]).decode(),
                                 row["operator"]))

    def commit(self, ordinal, metrics):
        with self.db:
            row = self.db.execute("SELECT metrics,metrics_digest FROM candidates WHERE ordinal=?",(ordinal,)).fetchone()
            if row is None:
                raise ValueError("unknown candidate")
            if row[0] is not None:
                if unpack(*row) != metrics:
                    raise ValueError("conflicting candidate result")
                return
            self.db.execute("UPDATE candidates SET metrics=?,metrics_digest=? WHERE ordinal=?",
                            (*pack(metrics),ordinal))

    def digest(self):
        h = sha256()
        for row in self.iter_rows():
            h.update(canonical(row))
            h.update(b"\n")
        return h.hexdigest()
