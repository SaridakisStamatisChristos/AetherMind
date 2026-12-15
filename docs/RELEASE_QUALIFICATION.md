# v1.0.0rc1 qualification and evidence boundaries

## Historical evidence

Campaign E source e33280f63cc1c73a4e2d041ca11cb4b7d671860d: push run 49501293663 and PR run 49501305475 completed successfully. The research job 152392147291 ran and replayed all 60 experiments. Its exact logged numerical summary is preserved in evidence/campaign-e-summary.json. The original complete benchmark is the GitHub Actions artifact 16859598999 (ZIP SHA-256 recorded in the summary); artifacts expire. The committed summary is not the full trace; reconstruct the full experiment at the original commit using its configuration and matching runtime.

Adaptive mean heldout score 0.7496008153815382 is below the zero predictor (0.75); uniform evolution scored 0.751194684731011. Adaptive strict correctness (absolute error <= 0.5) averaged 0.0018119678742993096. Adaptive won 3/12 against uniform and 7/12 against random. These are exploratory results, not evidence of superior cognition. Memory-reset effects are paired diagnostic measurements, not self-awareness.

## Identified objective pathology

Legacy fitness is mean task score + 0.10 × calibration - 0.002 × node count. A weak predictor with consistently low confidence can obtain a higher rank than a better predictor with imperfect calibration. A simple numerical counterexample is included in the unit tests. This is a plausible contributor to the observed failure, not a proven sole cause.

The optional performance objective ranks by task score only. Confidence and complexity remain reported, but neither directly controls selection. The original objective and its behavior remain available. On fresh seeds 200–211, both objectives run all five methods with matched candidate budgets and independent within-seed holdout episodes. The follow-up is exploratory and designed after seeing Campaign E; do not describe it as a preregistered confirmation. No superiority gate, no seed dropping, no automatic promotion. Compare like-for-like methods across the two fresh-seed jobs.

## Release gate

- All previous CI tests retained.
- Validate installed wheel and console command on Windows/Linux with Python 3.13/3.14.
- Validate legacy and performance-first selection and checkpoint/replay.
- Rerun historical experimental protocol plus the fresh objective comparison, archive signed differences and negative outcomes.
- Preserve exact source commits for replay: changed code fingerprints reject historical snapshots by design.
- Main merge, final version tag and licensing decision require explicit approval. The candidate version is 1.0.0rc1, not a published release.

Residual limitations: small synthetic worlds; finite predefined primitives and graph size; no unrestricted environmental generalization; no learned language or sensorimotor grounding; no proof of subjective consciousness or AGI; no external SOTA comparison. Equal candidate budgets do not imply equal computational costs. Checkpoint integrity is not authenticity. No independent external scientific review has been performed.

## Completed qualification at d5a72c30d1489ae33f3b611fc175101b6a69aa6d

Both push and PR workflows succeeded (49502058651, 49502066884), all seven jobs passed. The historical numerical summary matches Campaign E exactly. Fresh-seed results and artifact identifiers are committed in evidence/campaign-f-summary.json.

| Method | Legacy mean | Performance mean | Delta |
|---|---:|---:|---:|
| adaptive | 0.750619065 | 0.750007085 | -0.000611980 |
| uniform | 0.750134724 | 0.746435791 | -0.003698933 |
| fixed_topology | 0.753081498 | 0.748937842 | -0.004143655 |
| classic_ops | 0.751431745 | 0.747135263 | -0.004296482 |
| random | 0.750889266 | 0.754926816 | 0.004037550 |

No superiority established. Removing the calibration reward increased strict adaptive accuracy from 0.00457509 to 0.07033593 but worsened Brier score from 0.01163408 to 0.29912171. Mean score fell slightly. The task score is not classification accuracy. The unchanged historical objective remains the default. Do not select a winning objective based on these exploratory seeds.

The source release candidate passed all gates; subsequent evidence/diagnostic changes require their own CI. Licensing and final release approval remain open.
