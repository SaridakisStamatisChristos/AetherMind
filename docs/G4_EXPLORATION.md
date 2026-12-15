# G4 — factorial evolutionary exploration

The G1 modular runtime and original full-difficulty training and holdout generators remain unchanged. The question is whether a different search policy helps preserve specialist behavior and escape neutral/poor local optima, not whether more architectural capacity helps.

Two factors are crossed: (1) epsilon lexicase selection on the four task scores, using a randomized task ordering and median absolute deviation tolerances over the deduplicated current population plus archive; (2) a variation package combining single-gene-field mutations, adaptive perturbation scale and random immigrants. The original variation and fusion remain available. On four or more non-improving generations the local scale rises from .15 to .35 and immigration probability from .05 to .20. Every immigrant is charged a candidate evaluation. No hand-designed task solver or reference genome enters the population. Lexicase is an established evolutionary selection method, not a novelty claim.

Four methods: original G1 modular search (direct call); lexicase only; local-variation package only; both. All start with identical genomes and use identical fixed training episodes per seed. The aggregate training champion is retained and selects the final genome in every method. Holdout is disjoint and accessed only after selection. Factorial interactions are descriptive. The variation package has multiple changes and this experiment does not isolate their individual contributions. Candidate counts are equal, not wall time or node steps. Report costs, unique genotypes, per-task scores, signed paired differences and failures. Defaults: eight fresh seeds 500–507, 24 candidates, 18 generations, four methods = 13,824 evaluations. Replay doubles the budget. No outcome-based CI gates.

    python -m aethermind.exploration
    python -m aethermind.exploration --verify results/exploration.json

Full traces and runtime fingerprint are retained. The standalone runner has full replay; shared method-boundary recovery is available through research_recovery. G3 outcome is not assumed; G4 intentionally uses the unchanged full-difficulty environment to isolate search factors. G5 will investigate compute-matched budgets; G6 will investigate held-out distribution shifts.

## Observed G4 result

All ten jobs passed at edd1bb85ef1d322520b4efb051687b31f9d1bcd8, run 49505855033. Exact summaries and paired deltas are in evidence/g4-exploration-summary.json. Combined heldout mean 0.7518936229021206, baseline 0.7452557264772371; 4/8 paired wins. Combined used 1.1224477307496175 times baseline mean node updates. No superiority established; G5 uses fresh seeds and a common compute ceiling.
