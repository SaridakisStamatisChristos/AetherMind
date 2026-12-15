# H10 — adversarial qualification and release-candidate packaging

The prior green 1.2.0rc1 commit 2c7e635 remains frozen on engineering/native-execution. The successor 1.2.0rc2 uses native ABI 2 because the mandatory batch symbol is new. Old binaries must be rebuilt. The native contract harness tests invalid dimensions, lengths, indices, floating-point inputs, reset boundaries and 4,000 deterministic descriptor mutations. Linux builds a separate ASan/UBSan instrumented harness; the four ordinary native matrix jobs also execute the contract harness. This is a targeted adversarial test, not an external security audit.

Review scope and residual risks:

- Raw am_trace uses a trusted allocated-buffer contract; am_trace_batch validates lengths but cannot prove a C caller supplied real allocated buffers of those lengths. No unsafe external input parsing in native code.
- Native libraries are explicitly trusted local code. A digest is not a signature. No untrusted plugin or executable support.
- Journals are intended for trusted local storage. Bounds, SQLite checks, exclusive cooperative locks, ordered commits and replay detect corruption; hostile local modification, network filesystem locks, physical power loss and database authentication are not guaranteed.
- The CLI rejects output aliases of the database and known sidecars. Hard-link aliasing and hostile filesystem races are outside this trust boundary.
- Native compiler/OS/libm differences can affect evolutionary trajectories. Per-binary identities prevent mixed-backend replay. No unqualified deterministic cross-platform claim.
- No network service or mandatory runtime dependencies.

Each native CI job produces a wheel plus matching shared-library ZIP, installation instructions and a SHA-256 manifest with exact source commit and platform metadata. ZIP integrity verification does not execute or extract the files. The archive is a candidate artifact, not a signed package, platform-specific wheel or stable public distribution. Build dependencies pinned; compiler and OS builds not bitwise reproducible. Recommended distribution license: MIT, subject to owner approval and provenance review of the archival source. Do not merge or publish a stable release without explicit approval and all gates green. Final external audit and measured coverage target remain independent acceptance gates.
