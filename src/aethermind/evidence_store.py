"""Single-writer transactional, content-addressed search journal."""
import json
import os
import sqlite3
import zlib
from hashlib import sha256
from pathlib import Path
from .architecture import Architecture
from .persistence import canonical

MAX_RECORD_BYTES=1048576


class WriterLock:
    """Exclusive cooperative local-file lock; never unlink the lock file."""
    def __init__(self,path):
        self.handle=open(path,"a+b")
        try:
            self.handle.seek(0,2)
            if self.handle.tell()==0:
                self.handle.write(b"0")
                self.handle.flush()
            self.handle.seek(0)
            if os.name=="nt":
                import msvcrt
                msvcrt.locking(self.handle.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(self.handle.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:
            self.handle.close()
            raise RuntimeError("cannot acquire exclusive journal lock") from exc

    def close(self):
        try:
            self.handle.seek(0)
            if os.name=="nt":
                import msvcrt
                msvcrt.locking(self.handle.fileno(),msvcrt.LK_UNLCK,1)
            else:
                import fcntl
                fcntl.flock(self.handle.fileno(),fcntl.LOCK_UN)
        finally:
            self.handle.close()


def pack(value):
    raw = canonical(value)
    if len(raw)>MAX_RECORD_BYTES:
        raise ValueError("journal record exceeds size limit")
    return zlib.compress(raw), sha256(raw).hexdigest()


def unpack(blob, digest):
    if len(blob)>MAX_RECORD_BYTES+65536:
        raise ValueError("compressed journal record exceeds size limit")
    decoder=zlib.decompressobj()
    try:
        raw=decoder.decompress(blob,MAX_RECORD_BYTES+1)
    except zlib.error as exc:
        raise ValueError("invalid compressed journal record") from exc
    if len(raw)>MAX_RECORD_BYTES or decoder.unconsumed_tail or decoder.unused_data or not decoder.eof:
        raise ValueError("invalid or oversized compressed journal record")
    if sha256(raw).hexdigest() != digest:
        raise ValueError("journal checksum mismatch")
    value = json.loads(raw)
    if canonical(value) != raw:
        raise ValueError("noncanonical journal record")
    return value


class Journal:
    def __init__(self, path, metadata):
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock=WriterLock(str(self.path)+".lock")
        self.db=None
        try:
            self.db=sqlite3.connect(self.path,timeout=30)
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
                self.db.execute("CREATE INDEX IF NOT EXISTS candidate_generation ON candidates(generation,ordinal)")
                self.db.execute("CREATE INDEX IF NOT EXISTS candidate_pending ON candidates(ordinal) WHERE metrics IS NULL")
                row = self.db.execute("SELECT body,digest FROM meta WHERE id=1").fetchone()
                if row is None:
                    self.db.execute("INSERT INTO meta VALUES (1,?,?)", pack(metadata))
                elif unpack(*row) != metadata:
                    raise ValueError("incompatible search journal")
        except BaseException:
            if self.db is not None:
                self.db.close()
            self.lock.close()
            raise

    def close(self):
        try:
            self.db.close()
        finally:
            self.lock.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def count(self):
        total,done,lo,hi,last=self.db.execute("""SELECT count(*),count(metrics),
            min(ordinal),max(ordinal),max(CASE WHEN metrics IS NOT NULL THEN ordinal END)
            FROM candidates""").fetchone()
        if (total and (lo!=0 or hi!=total-1)) or (done and last!=done-1):
            raise ValueError("noncontiguous journal prefix")
        return done

    def audit(self):
        if self.db.execute("PRAGMA quick_check").fetchall()!=[("ok",)]:
            raise ValueError("SQLite integrity check failed")
        if self.db.execute("PRAGMA foreign_key_check").fetchone() is not None:
            raise ValueError("journal foreign key violation")
        self.count()
        return self.digest()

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
            pending=self.db.execute("SELECT ordinal FROM candidates WHERE metrics IS NULL ORDER BY ordinal LIMIT 1").fetchone()
            if pending is None or pending[0]!=ordinal:
                raise ValueError("candidate commits must be contiguous")
            self.db.execute("UPDATE candidates SET metrics=?,metrics_digest=? WHERE ordinal=?",
                            (*pack(metrics),ordinal))

    def digest(self):
        h = sha256()
        for row in self.iter_rows():
            h.update(canonical(row))
            h.update(b"\n")
        return h.hexdigest()
