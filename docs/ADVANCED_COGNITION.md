# Campaign D: cognitive mechanisms and experimental probes

The advanced profile adds four evolvable operations: state-dependent soft routing (attention), a bounded gated accumulator, previous-output feedback (selfread), and a local state-difference nonlinearity (delta). These are computational primitives, not claims about biological attention or subjective awareness.

The four seeded environments are cued recall amidst distractors, hidden context switching, elapsed-time threshold discrimination, and noisy latent-state estimation. A distinct initial cue identifies the task. Unscored steps affect state; only scored targets contribute to performance and confidence metrics. Targets never enter the graph runtime. Random guesses are not the only baseline: a zero prediction scores .75 on every +/-1 target under normalized squared error.

The second output estimates probability of first-output error <= .5. Brier score and the descriptive best constant-confidence reference are reported alongside accuracy. A positive calibration gain indicates better empirical Brier performance than the in-sample constant reference, not self-awareness.

Final held-out diagnostics replay identical sensory sequences under full recurrent reset, previous-output state clamp, and one previous-state node lesion at a time. Signed paired deltas may be negative; they indicate dependence under that intervention, not unique mechanism identification. Intervention metrics are not used in candidate selection.

Classic sampling and task semantics remain unchanged. The new profile changes the experiment configuration schema and source fingerprint, so use the Campaign C commit for exact replay of old bundles. A matched-budget multi-seed comparison against random search, fixed topology and classic vocabulary remains Campaign E; no superiority claim is made.
