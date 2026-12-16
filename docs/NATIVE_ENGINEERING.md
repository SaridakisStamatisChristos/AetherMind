# Native engineering candidate 1.2.0rc1

The qualified 1.1.0rc1 reference (96db5625ea58ce066b77bd7629a17c786bf7357c) passed all 12 jobs and remains frozen on research/modular-cognition. This branch is a successor, not a replacement of historical research. Existing algorithms and default replay behavior are preserved.

## Build and run

    python -m pip install .
    cmake -S native -B build/native -DCMAKE_BUILD_TYPE=Release
    cmake --build build/native --config Release
    aethermind-fast results/search.sqlite --workers 2
    aethermind-fast results/search.sqlite --workers 2 --verify

For a native run use a new journal and provide --native with the built shared library path (Linux libaethermind_native.so, Windows Release/aethermind_native.dll). The native backend uses explicit local trusted library loading, ABI version validation, fixed bounds, separate buffers, disabled floating point contraction/fast math. It does not execute generated code or call external services. It batches whole episodes. Flat and flexible reference runtimes use the same ten primitive semantics. Native numerical parity is tested within tolerances, not asserted across compilers or chaotic long trajectories. Binary hash and runtime/source identity prevent silently mixing backends.

    aethermind-fast results/native.sqlite --native build/native/libaethermind_native.so --workers 2 --stop-after 17
    aethermind-fast results/native.sqlite --native build/native/libaethermind_native.so --workers 2
    aethermind-fast results/native.sqlite --native build/native/libaethermind_native.so --verify

## Search and evidence

The new generational engine shares one evaluation, selection, proposal, journal and recovery pipeline across flat and flexible architectures. Flexible genomes evolve one to eight modules, zero to eight memory slots and one to eight internal cycles, with validated semantic channel remapping on resize. The original two-module runtime is not modified. Per-slot seeded RNG gives deterministic proposals; the coordinator commits in ordinal order regardless of worker completion. Python evaluation uses process workers; native evaluation uses threads (ctypes calls release the GIL, Python preparation/scoring does not). Each generation's proposals are committed before evaluation. Each evaluated candidate is committed transactionally, with compressed canonical JSON and deduplicated genotype records. On restart only uncommitted candidates are evaluated; in-flight computation can be lost. One coordinator per journal is required; SQLite WAL files must remain with the database until safely closed/checkpointed. No multi-host writer support. Full replay independently reconstructs proposals and candidate metrics in a temporary journal. The checksum is not a signature. Trusted local journals only.

Selection maintains only the recent population, global champion and four task specialists; replay and journal digests stream records from SQLite. Storage grows with candidate count but selection memory is bounded by population and graph size. Compression ratios depend on workload; no guaranteed disk savings over every format. Search budget is candidate count, resource counters are reported but not hard-capped in the new runner; G5 remains the hard-cap research baseline. No performance or intelligence superiority is asserted. Existing research runners remain for replay; wholesale deduplication would invalidate their source fingerprints.

## Qualification

Native CI builds on Linux and Windows with Python 3.13 and 3.14, runs differential, topology fuzz, parallel/resume and historical unit tests, and measures 96-candidate workloads with serial Python, two Python processes, serial native and two native threads. Timings include worker startup and are descriptive; no speedup is assumed. The coverage job reports actual branch/line coverage and runs three explicit critical fault-injection mutants. Build dependency pinned; compiler/OS/libm binaries are not bitwise reproducible across hosts. No external audit or formal proof. Apache-2.0 licensing is declared in LICENSE and package metadata. Publication requires successful release qualification and a version-matching release-candidate tag on the promoted research branch. The historical qualification commit remains addressable.
