# H6 — deterministic training resource ceiling

SearchConfig.compute_cap optionally limits training node updates plus external memory slot updates, the same abstract unit as G5. Preflight each generation in proposal order, stage only the affordable prefix, and terminate on the first unaffordable proposal. A shortened final generation is permitted. Every staged candidate is charged exactly once when committed; failed or interrupted physical computations may be repeated, so this is a logical experimental budget, not a physical CPU-time or energy limit. Holdout and replay are outside the training cap. Workers and batch size are execution parameters, not selection inputs. The cap must cover at least one possible initial candidate. Report spent units, rejected candidate cost, termination reason and actual evaluation count.

    aethermind-fast results/capped.db --compute-cap 1000000 --workers 2

Tests cover exact exhaustion, partial generations, resume, replay, candidate-limit termination and invalid caps. No affordability retries. Historical G5 remains unchanged.
