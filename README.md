# Nonogram Solver — BigInt GAC + BP Decimation + DFS

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Node 22](https://img.shields.io/badge/Node-22-green.svg)](https://nodejs.org/)
[![make.fun bounty](https://img.shields.io/badge/make.fun-bounty-blue.svg)](https://make.fun/c/nonogram-solver-01-run-20261202)

Entry for the make.fun bounty [nonogram-solver-01-run-20261202](https://make.fun/c/nonogram-solver-01-run-20261202): solve ten nonograms (15x15 to 70x70) in one 60-second run.

Exact BigInt line DP (GAC, per-line cached) + loopy belief propagation + probe-guided decimation with conflict-directed backjumping + component DFS with placement branching, under one shared deterministic work budget. No dependencies; Node 22 built-ins only. Run: `node main.ts` (reads /input, writes /output).
