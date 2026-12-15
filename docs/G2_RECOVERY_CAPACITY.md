# G2 — recovery and capacity isolation

G1 semantics and search are unchanged. The experimental runner now saves an ordered prefix of completed seed/method results with source/runtime fingerprint and checksum. Resume skips those searches and starts at the next method. An interrupted individual method restarts from its seed; this is not generation-level recovery. Full replay independently recomputes recorded methods, including all traces. Structural validation checks identity, ancestry, budget and training champion; it is not authentication. Old G1 bundles require the historical commit because the runner fingerprint changes.

    python -m aethermind.modular_research --checkpoint results/state.json --stop-after 3
    python -m aethermind.modular_research --verify results/state.json
    python -m aethermind.modular_research --resume results/state.json

Capacity witnesses are hand-constructed task-specific genomes, never imported by the search. They use only actual runtime primitives and sensory streams. Cued recall and context switching have exact witnesses using external registers; disabling memory reduces each to a zero predictor. A one-node conditional-mean estimator is a positive control for hidden signal. These do not prove that a single genotype can solve all tasks, do not establish interval capacity, and do not demonstrate emergence. Fresh diagnostic seeds 700–711 are separate from search seeds. No performance threshold is applied to evolved champions.

## Observed G1 result

The full G1 experiment and replay passed at e89c1f4d7c5e234a99134f19bf0a89da6ff9bb3f, run 49503563248. See evidence/g1-modular-summary.json for the exact logged summary, paired differences and artifact provenance. The complete modular mean was 0.7550643473376885; no-memory mean 0.7582437945669547; flat mean 0.7545929028069428. Complete modular search used 3.872083775185578 times the mean training node updates of flat search. These exploratory results do not establish superiority. The positive controls in G2 test whether external memory is representationally useful despite its failure to provide a demonstrated search advantage.
