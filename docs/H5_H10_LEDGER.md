# H5–H10 engineering continuation

Frozen predecessor: 2c7e635acdf69eba24452a68e9d5446da4b0aed3, 17/17 qualification jobs passed. Successor branch engineering/final-qualification.

| Campaign | Scope | Evidence required |
|---|---|---|
| H5 | Multi-candidate native batches | Exact same-binary batch parity and resume parity |
| H6 | Logical hard resource cap | Exact exhaustion, rejected cost, resume/replay |
| H7 | End-to-end scale | Seven execution modes, three repetitions, 2,048-candidate stress |
| H8 | Storage and recovery | Actual subprocess exits, prefix checks, locking, bounded records |
| H9 | Coverage and mutation | Native-inclusive measured coverage; eight targeted mutants |
| H10 | Robustness and packaging | Native sanitizer harness, verified offline candidate ZIPs, full regressions |

All code is subject to final CI. Stable release, license and external audit not yet approved or completed. No scientific superiority claims follow from the engineering results.
