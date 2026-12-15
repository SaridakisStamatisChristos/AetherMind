# Engineering successor 1.2.0rc1

The complete 1.1.0rc1 reference is frozen on research/modular-cognition at 96db5625ea58ce066b77bd7629a17c786bf7357c (12/12 CI jobs). The new engineering branch adds a separate consolidated search engine, without modifying original campaign algorithms or replacing negative findings.

* Flexible architecture: 1–8 modules, 0–8 external registers, 1–8 cycles and 1–32 graph nodes per module. Tail growth/shrink remaps active signal and memory channels; surviving channels retain their semantics. Flat and fixed-modular profiles are available.
* Optional C++17 extension: same synchronous graph rules and bounded memory commits as the Python oracle. Compiled native builds are opt-in with AETHERMIND_NATIVE=1; Python is the default and no compiler is required for it. Native extension errors are explicit, not silently redirected. Float rounding and math libraries can differ; identical cross-backend selection is not guaranteed. Backend and binary hash are part of run identity.
* Parallelism: process pool uses spawn on all platforms; immutable genome records and training suites are sent to workers. The coordinator builds deterministic generation plans, consumes results in order and owns the only SQLite writer. Worker count does not affect the Python search sequence. Each committed candidate is recoverable; work performed but not committed can be repeated after interruption.
* Ledger: SQLite WAL with FULL synchronous transactions, genome deduplication, per-candidate chained digests and deterministic plan reconstruction. Verification opens read-only, independently recomputes recorded evaluations and verifies the plan. Digests detect corruption, not malicious authorship; this remains a trusted local tool. Single coordinator per database. Runtime fingerprints reject incompatible resumes. Storage is incremental; archive scans during resume are linear in committed candidate count. Parallel generation evaluation has a synchronization barrier.
* Testing: deterministic mutation fuzzing and backend differential tests, candidate-level recovery tests, native matrix builds, coverage reports, three explicit source mutation controls, same-environment pure wheel byte comparison. The native compiler binary is not claimed to be reproducible across machines. Benchmark reports identical workload median throughput after warmup and excludes ledger writes/process startup. No speed claim before observation.
* MIT software license selected for implementation and accompanying original software docs; archived foundation content remains separately identified. Final publication and merge remain approval-gated.

Install:
    python -m pip install .
    AETHERMIND_NATIVE=1 python -m pip install .  # POSIX; PowerShell: $env:AETHERMIND_NATIVE='1'
Run:
    aethermind-fast run results/search.db --profile flexible --backend native --workers 4
    aethermind-fast resume results/search.db --workers 4
    aethermind-fast verify results/search.db
    python -m aethermind.engine_benchmark

The new search is a unified successor for future research, not a byte-compatible replacement for A–G6 algorithms. Existing APIs remain in place. The engine is bounded, not unrestricted intelligence. Historical full raw traces have finite artifact retention; archived summaries are permanent repository content. Full-project mutation coverage, sanitizers, formal verification and independent external review remain open.
