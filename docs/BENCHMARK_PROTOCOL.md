# Campaign E: exploratory matched-budget protocol

Primary outcome: mean of the four held-out task scores (normalized squared-error score, higher is better). Selection uses training rank only. Each method gets population × generations training candidate evaluations, including repeated elites. Candidate counts are matched, not wall-clock or node-computation cost; training node steps and distinct genome counts expose these differences. All five methods use identical train/holdout streams per seed. The zero predictor is a descriptive non-search reference (.75 mean score), not a matched-budget competitor.

Comparators:
- adaptive: full advanced vocabulary, structural/parameter/fusion search and adaptive operator weighting.
- uniform: same search, uniform operator weighting.
- fixed_topology: same parent/elite/archive policy, parameter perturbation only. Each candidate retains one of the initial topologies.
- classic_ops: same advanced tasks and full adaptive search, restricted to the six classic primitives. Initial samples differ because the primitive distribution differs.
- random: same initial four-node population, then independent uniform size sampling from 1–8 and fresh coefficients/topology. This fixed size prior is not an exhaustive random-search baseline.

Defaults are seeds 100–111, 24 candidates × 12 generations, four training episodes per task, 24 time steps, twice as many holdout episodes. Seeds are distinct and train/holdout seed streams disjoint. The comparison is exploratory, not a preregistered confirmatory study; no statistical significance or external SOTA claim is made. Report paired deltas, wins/ties/losses, range, median, per-task scores, Brier score, accuracy, intervention deltas and computational budget. Negative findings must remain in the archive. No outcome-based gate, seed dropping or retuning.

Each result includes the selected genome, exact candidate trace (identity, training rank and node count), trace digest, training/holdout scores and runtime/source fingerprint. Full architecture ancestry is available from individual evolutionary runs; the benchmark compact trace does not embed every candidate's genotype. Replay reconstructs the benchmark using the recorded configuration. The integrity checksum is not authentication.

    aethermind benchmark --output results/benchmark.json
    aethermind verify results/benchmark.json --replay

The normal cross-platform CI runs a small replayable comparison. A separate Linux 3.14 job runs the 12-seed default experiment, publishes the complete evidence artifact and writes the summary to its job log. A green CI proves execution and consistency, not superiority.
