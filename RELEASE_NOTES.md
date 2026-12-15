# AetherMind v1.2.0

First stable public release of the reproducible cognitive-architecture research laboratory. MIT licensed, Python 3.13/3.14, optional C++17 native execution, no mandatory third-party runtime dependencies. Native execution requires a matching ABI-2 library and a new journal.

## Included
- A–F foundational cognitive architecture research and deterministic checkpoints.
- G1–G6 modular cognition, curriculum, controlled resource budgets and transfer experiments.
- H1–H10 native execution, flexible topology, parallel evaluation, candidate-level transactional SQLite journals, streaming replay, batched native evaluation, resource ceilings and crash recovery.
- Linux and Windows offline native bundles with wheel, library, installation instructions, license and SHA-256 manifest.

## Evidence from the qualified predecessor
Commit 8df63158d022555ae72596d7e3d432ac243e2fee passed 19/19 CI jobs, including 90 unit tests, 90% combined coverage, eight targeted mutation probes and ASan/UBSan native contract checks. The measured 192-candidate workload achieved a 3.16x complete-search speedup on its tested runner. A 2,048-candidate run paused at candidate 777, resumed and independently replayed successfully. Exact evidence is in evidence/h5-h10-qualification.json. These measurements are workload-specific, not universal performance guarantees. The stable release commit must separately pass both complete qualification workflows before publication.

## Scientific and engineering limitations
The experiments do not establish general intelligence, consciousness, robust environmental generalization or superiority over simpler predictors. Resource budgets count logical node and memory updates rather than physical CPU time. Native binaries are platform-specific trusted code; hashes detect corruption, not authenticity. The 95% coverage aspiration and independent external security audit remain outstanding. Historical evidence and branches are preserved; replay of earlier journals requires their original source/runtime. No bitwise cross-platform reproducibility or formal whole-program proof is claimed.
