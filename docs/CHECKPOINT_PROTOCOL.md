# Campaign C: persistence contract

A checkpoint is written after a complete generation and breeding of its successor. It contains the immutable configuration, runtime fingerprint, full lineage, history, next population and Python PRNG state (including cached Gaussian). The archive, champion and adaptive operator counts are reconstructed from lineage on resume. The final boundary has an empty population and can regenerate the final holdout result.

## Usage

    aethermind awaken --seed 42 --population 24 --generations 12 --checkpoint results/state.json --stop-after 4
    aethermind verify results/state.json --replay
    aethermind resume results/state.json --output results/discovery.json
    aethermind verify results/discovery.json --replay

The CLI discovery format now wraps the original result under payload.result and includes runtime metadata and SHA-256. The Python run() result schema is unchanged. Checkpoints require matching runtime and source fingerprints; no cross-version migration is promised. Same fingerprint is a necessary compatibility guard, not a guarantee of bitwise agreement on arbitrary hardware.

Integrity checks detect accidental corruption; an attacker can recompute a digest. Optional replay reruns the experiment to compare exact data under the current runtime. Checkpoint restore validates structural history but does not independently re-evaluate every recorded candidate; use replay for that assurance. Files are intended for trusted local research, not arbitrary untrusted large inputs. Atomic replace prevents partial publication under ordinary process interruption; power-loss durability, concurrent writers, remote filesystems, and adversarial authenticity are outside the contract. Resume reuses the saved generation budget and cannot silently extend it. Memory usage and checkpoint size grow with full lineage.
