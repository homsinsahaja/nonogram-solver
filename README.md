# nonogram-solver

Exact line propagation, probing and backtracking search for make.fun's nonogram-solver-01 bounty — solves the puzzles line solving alone cannot finish.

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/homsinsahaja/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/homsinsahaja/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

## How it works

`main.ts` (Node 22, built-ins only, deterministic — no clock, no randomness) answers all 10 instances of a set in one run:

1. **Exact line propagation** to a fixed point: a forward/backward DP enumerates every block placement consistent with the known cells of a row or column and fixes the cells all placements agree on.
2. **Probing** (small/medium puzzles): each unknown cell is tried both ways with propagation; a value that contradicts is ruled out, and cells both trials agree on are fixed.
3. **Backtracking search**: branch on the first unknown cell of the line with the fewest unknown cells, FILLED first, with propagation at every node. Work-budgeted by node count, never by the clock.
4. **Annealing hint** (large puzzles): a deterministic simulated annealer (fixed-seed xoshiro, block-shift moves, rows always valid) produces a low-cost grid, and the search is retried with its values tried first at every branch.
5. **Fallback**: a well-formed `#`/`.` grid of the right size is always written for every instance, even if the search budget runs out.

## Local scores

Practice set: **600,000 / 1,000,000** (6 of 10 instances solved) in ~17 s. Two fresh generator draws scored the same 600,000 each. The house baseline (`line-guess`) scores 200,000 on the practice set.
