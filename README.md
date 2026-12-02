# Nonogram Solver — GAC + BP Decimation + CDCL

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Node 22](https://img.shields.io/badge/Node-22-green.svg)](https://nodejs.org/)
[![make.fun bounty](https://img.shields.io/badge/make.fun-bounty-blue.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)

Entry for the make.fun bounty [nonogram-solver-01-run-20261202](https://make.fun/c/nonogram-solver-01-run-20261202): solve ten nonograms (15×15 up to 70×70) in one 60-second run, every grid satisfying all row and column clues.

## Approach

- **Exact line solver (GAC):** a 3-word bitset DP computes, for each row/column, the cells that can be filled/empty in some placement consistent with the clue and current assignments; results are memoised in a per-line open-addressing cache keyed by the line's filled/empty masks.
- **Belief propagation:** loopy BP over line factors (forward–backward placement weights) gives per-cell beliefs used to guide every search stage.
- **Repair / local search:** line coordinate descent plus a WalkSAT-style repair quickly close easy instances and seed good phases.
- **BP-guided decimation with CBJ:** confident cells are fixed in small batches with propagation; contradictions trigger conflict-directed backjumps over the decision stack, with failed-literal probing and common-implication fixing. A component-focused DFS finishes small residuals.
- **CDCL conflict learning:** 1-UIP analysis over line/nogood reasons, VSIDS with phase saving and target phases, LBD-based nogood deletion, Glucose-style restarts, placement branching, root and restart probing, and BP-guided decision bursts at restarts.
- **Staged portfolio:** the driver spends one shared work budget across the set — a modest classic attempt per puzzle first, then big staged attempts (classic variants, then CDCL) on whatever remains unsolved, largest first.

## Determinism

All budgets are work counters (never the wall clock) and all randomness comes from seeded PRNGs, so two executions on the same set produce byte-identical output. Every instance always gets a format-valid answer file; solved grids are verified against all clues before being written.

## Run

```
node main.ts   # reads /input/<id>/puzzle.txt, writes /output/<id>/solution.txt
```

No dependencies; Node 22 built-ins only.
