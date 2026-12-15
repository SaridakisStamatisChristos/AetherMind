# Post-qualification research direction

The observed plateau near the zero predictor persists after removing the calibration and size rewards. Treat the plateau as a scientific failure to explain, not a software qualification failure.

A task-aware positive control is provided in diagnostics.py. It receives the same sensory stream but knows the task rules and hidden-signal transition/emission model. This control is not comparable to an autonomous architecture search under equal budgets. Its purpose is to detect malformed tasks and establish available signal. It is not imported by the evolutionary engine and never participates in fitness or candidate generation.

Next research hypotheses (not implemented):
1. Search the representation capacity separately from optimization efficiency. Use known task-specific reference graphs, then assess whether a single bounded graph can represent all four task rules.
2. Measure training/holdout gaps and task-wise progress; disambiguate poor search from insufficient capacity or task interference.
3. Investigate modular recurrent computation, longer internal processing, and evolvable external memory with fixed evaluation budgets.
4. Introduce curriculum and diversity based on per-task behavior; test against existing unchanged baselines on fresh seeds.
5. Establish meaningful above-zero and task-specific performance before broadening to more complex environments.

No task solver should be injected into the evolved candidate population as an undisclosed shortcut. Preserve negative results and distinguish demonstration of capacity from emergence.
