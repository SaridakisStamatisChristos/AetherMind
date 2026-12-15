# AetherMind v1.2.0

MIT-licensed cognitive architecture research laboratory. See [release notes](RELEASE_NOTES.md), [license](LICENSE), [qualification evidence](evidence/h5-h10-qualification.json), and [release publication gate](docs/RELEASE_PUBLICATION.md). Stable publication requires both CI workflows to pass on the exact release commit.

Autonomous Cognitive Architecture Discovery Laboratory, based on the archival ACAM specification in foundation/.

AetherMind evolves bounded computational graphs rather than assuming a predefined cognitive architecture. It measures observable behavior, not subjective experience. No claim of consciousness, AGI or scientific novelty is made.

## Run locally

Python 3.13 or 3.14; no runtime dependencies, cloud, or GPU required.

    python -m pip install .
    aethermind awaken --seed 42 --population 24 --generations 12
    python -m unittest discover -s tests -v

The JSON archive includes every candidate genome, generation, parent identities, operator, training metrics, diversity cells, champion, and independent held-out metrics. Seeded replay is intended within the same runtime; floating-point differences between platforms are possible. Use --fixed-strategy for an operator-selection ablation.

## Persistent experiments

    aethermind awaken --generations 12 --checkpoint results/state.json --stop-after 4
    aethermind resume results/state.json
    aethermind verify results/discovery.json --replay

Checkpoint state includes the next population and PRNG state. Discovery files now use a versioned integrity envelope; the prior result fields are under payload.result. See [checkpoint protocol](docs/CHECKPOINT_PROTOCOL.md) for limitations.

## Advanced cognitive profile

    aethermind awaken --profile advanced --seed 42 --population 24 --generations 12
    aethermind verify results/discovery.json --replay

Adds state-dependent attention, gated integration, output feedback and local state differences, with four partially observable tasks and paired memory/feedback/node interventions. See [experimental contract](docs/ADVANCED_COGNITION.md).

## Comparative research

    aethermind benchmark --output results/benchmark.json
    aethermind verify results/benchmark.json --replay

Five matched-candidate-budget methods, paired holdout metrics, reproducible candidate traces and signed differences. See [benchmark protocol](docs/BENCHMARK_PROTOCOL.md). Results are exploratory, including negative findings.

## Research findings

The initial 12-seed benchmark did not demonstrate adaptive superiority or meaningful performance above a zero predictor. See [preserved observations](evidence/campaign-e-summary.json) and [qualification report](docs/RELEASE_QUALIFICATION.md).

A separate performance-first objective removes the direct confidence and size terms from selection, while retaining their measurements. The original objective remains the default for historical comparisons.

    aethermind awaken --profile advanced --objective performance
    aethermind benchmark --objective performance --seeds 200 201 202 203 204 205 206 207 208 209 210 211

The fresh-seed follow-up did not establish a performance advantage from the new objective. See [complete follow-up summary](evidence/campaign-f-summary.json).

## Task-solvability diagnostics

    python -m aethermind.diagnostics

A separate, task-aware reference uses only sensory inputs and known task rules; it is a positive control for the experimental environments, not an evolved architecture or matched-budget competitor.

## Research design

Synchronous recurrent graphs contain sum, product, tanh, gating, leaky memory and oscillatory primitives. Mutation changes topology, operations and weights. Recombination maps donor edges into the recipient graph. Selection uses performance, calibration, parsimony and a two-dimensional behavioral archive. The adaptive operator scheduler estimates improvement frequencies with smoothing; it is not an unrestricted self-modifying agent.

The four initial tasks are delayed recall, conditional transformation, running parity and next-symbol prediction. Confidence is calibrated against observed error. These are deliberately simple computational proxies, not evidence of consciousness. Holdout seeds are disjoint from training seeds within a run; held-out metrics are not used in selection.

## Campaigns

- A: immutable graph representation, runtime and seeded probes.
- B: mutation, recombination, archive, lineage and adaptive operator selection.
- C: checkpoint/resume and tamper-evident experiment bundles.
- D: richer environments, self-model interventions, attention and temporal mechanisms.
- E: multi-seed matched-budget baseline and ablation campaign.
- F: independent scientific qualification, packaging and release.

A–F source release candidate v1.0.0rc1 passed all seven CI jobs. Historical and follow-up numerical evidence is preserved; that historical candidate was not separately released. Original specification preserved separately.

## Experimental modular cognition

    python -m aethermind.modular_research

Two recurrent modules, evolvable routing, external registers, internal cycles and task-specialist search, with four matched-candidate-budget comparators. See [G1 protocol](docs/MODULAR_RESEARCH.md). The qualified release-candidate branch is unchanged.

G2 adds [recoverable method-level experiments and isolated capacity witnesses](docs/G2_RECOVERY_CAPACITY.md).

G3 adds [progressive environmental curricula](docs/G3_CURRICULUM.md), with adaptive, scheduled and static training controls.

G4 adds [factorial evolutionary exploration](docs/G4_EXPLORATION.md): epsilon lexicase and less destructive variation, with unchanged full-difficulty controls.

G5 adds [hard compute-budget research](docs/G5_COMPUTE.md), separating architecture search gains from extra runtime node and memory updates.

G6 adds [frozen-genome transfer experiments](docs/G6_TRANSFER.md), including distribution shifts and controlled task switching without state reset.

## Extended qualification and recovery

The full G1–G6 predecessor passed 12 CI jobs. See [scientific synthesis and release boundaries](docs/EXTENDED_QUALIFICATION.md) and [G6 evidence](evidence/g6-transfer-summary.json). The extended candidate v1.1.0rc1 passed all twelve qualification jobs. Shared recovery: `python -m aethermind.research_recovery run g6 --checkpoint results/g6-state.json`.

## Native engineering

Version 1.2.0rc1 adds an optional C++17 sequence kernel, variable topology, deterministic parallel search and candidate-level SQLite recovery. See [native engineering protocol](docs/NATIVE_ENGINEERING.md). Existing scientific experiments remain available and unchanged.

## Final engineering foundation

The H5–H10 successor adds native multi-candidate batching, a logical training compute cap, end-to-end scaling qualification, crash-tested storage, native-inclusive coverage and checksummed candidate bundles. See [campaign ledger](docs/H5_H10_LEDGER.md) and [release gate](docs/H10_RELEASE_GATE.md). Rebuild the ABI-2 native library before use. Historical references remain unchanged.
