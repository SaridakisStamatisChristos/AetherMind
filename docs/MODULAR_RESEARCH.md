# G1: modular cognitive architecture experiment

Branch research/modular-cognition extends the qualified RC without modifying it. Hypothesis: modular routing, external memory, internal cycles, and task-specialist diversity may overcome the flat graph plateau. The architecture is deliberately bounded and does not implement a hand-coded task solver.

Two evolvable recurrent subgraphs consume inputs routed from a shared eight-channel bus (two sensors, four previous module outputs, two persistent external registers). Each internal cycle reads a snapshot and updates both modules synchronously. Between one and three cycles are selected by the genome. External registers commit only after the final cycle using evolvable source/gate routing, and reset between episodes. Readout routing, module structure, edges and coefficients are evolvable. Memory and one-cycle ablations disable these features during both training and evaluation. No task labels enter the graph; the initial sensory cue is part of the existing environment.

Search retains a task-score diversity archive and one specialist per task. The weakest task of the current aggregate champion influences specialist parent sampling. This is adaptive parent emphasis, not a graduated environment-difficulty curriculum. The uniform-focus ablation samples specialists uniformly. All candidates always see the same four tasks and final champions maximize aggregate training score, never holdout score. This prevents cross-curriculum score comparisons.

Five methods: modular, no_memory, one_cycle, uniform_focus and unchanged performance-first flat search. The modular methods share the exact same initial genomes; flat uses its original initialization. Equal candidate counts are not equal compute: report actual training node steps and memory slot updates separately. No novelty or superiority claim is made. Confidence calibration is descriptive.

Default eight fresh seeds 300–307, 24 candidates × 20 generations × five methods: 19,200 candidate evaluations. All genotype records, ancestry, metrics and negative findings are stored. No seed dropping. The existing advanced environment, held-out split and zero reference are unchanged. This branch is exploratory, not a preregistered confirmatory study.

    python -m aethermind.modular_research --output results/modular.json

The new runner publishes an integrity envelope and full traces; replay with the dedicated command below, which checks the envelope, source/runtime identity, and every recorded result. G2 adds method-boundary checkpoints, independent replay and constructive capacity witnesses. Legacy CLI verify --replay remains separate.

    python -m aethermind.modular_research --verify results/modular.json

Joint capacity, interval witness, graduated environmental curriculum, equal-node-step comparison and further architectural expansion remain open.
