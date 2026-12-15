# Extended research release candidate 1.1.0rc1

## Verified predecessor

Source 165bd05f3814e06a76c4438c02559d4774d6eee7 on research/modular-cognition passed all 12 CI jobs in run 49507571184 (four OS/Python jobs and eight research jobs). The original RC remains at ded914da43a170ecc45221e7c2813adf2ade8edc. Main and release publication remain unchanged.

## Evidence synthesis

The normalized squared score for +/-1 targets is 1 - mean squared error / 4, with a zero predictor scoring exactly .75. It is not classification accuracy. The following experiments use different seeds/budgets and should not be pooled as a single treatment comparison.

| Campaign | Observed result | Disposition |
|---|---|---|
| E | Adaptive .74960 vs uniform .75119 | No demonstrated adaptive advantage |
| F | Fresh-seed adaptive legacy .75062 vs performance .75001 | Objective change did not resolve plateau |
| G1 | Modular .75506 vs flat .75459; no-memory .75824 | Added capacity did not establish net benefit |
| G2 | Exact task-specific recall/context witnesses; replayable recovery | Capacity exists individually; no joint proof or emergence |
| G3 | Both curricula .74459 vs static .74591; no early promotion | No benefit under tested schedule |
| G4 | Combined .75189 vs baseline .74526, 4/8 wins | Small exploratory signal, unequal node cost |
| G5 | Flat evolution .75742 vs modular combined .74919 at shared resource cap | Simpler search favored in this regime |
| G6 | Modular evolution shifted mean .74943 vs flat .74202, 3/8 paired wins | No mean shifted score above zero reference |

Every negative outcome is retained. The complete numerical summaries are committed under evidence/, with original source/run/artifact provenance. Artifact retention is finite; committed summaries are not complete raw traces. Historical replay requires the exact source and compatible runtime. No independent external scientific review has been conducted.

## Shared recovery closure

G3–G6 expose an optional executor seam in experiment(), leaving their default search behavior unchanged. The shared recovery runner uses the original search and experiment functions. Completed searches are sealed and saved atomically at method boundaries; summaries and G6 transfer evaluation are rebuilt from frozen saved champions. Recovery validates ordered prefixes, candidate identity, ancestry, champion and compute ledgers; exact replay detects resealed numerical falsification. It is not signature authentication and not recovery inside an interrupted method. Tests compare against default experiment outputs and check completed searches are not rerun.

    python -m aethermind.research_recovery run g6 --checkpoint results/g6-state.json --stop-after 3
    python -m aethermind.research_recovery verify results/g6-state.json
    python -m aethermind.research_recovery resume results/g6-state.json
    python -m aethermind.research_recovery verify results/g6-extended.json

Runner source fingerprints change; previous bundles should be replayed at their pinned commits. No historical numerical results are replaced.

## Release boundaries

The new candidate is a research toolkit, not a capable cognitive agent. Current methods show weak task learning and no robust generalization under tested budgets. There is no demonstrated subjective awareness, AGI, unrestricted environment transfer, external scientific validation or formal whole-program proof. Resource counters are not measured FLOPs or wall time. The hypothesis that search efficiency is the primary bottleneck remains open, alongside representation, multi-task interference, objective design and task/seed variability. No release tag, licensing decision or merge without approval. The final candidate requires its own CI before qualification.
