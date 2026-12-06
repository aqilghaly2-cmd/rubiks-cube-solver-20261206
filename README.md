# Rubik's Cube Solver — make.fun run 2026-12-06

![Competition](https://make.fun/badge/rubiks-cube-solver-01-run-20261206.svg)
![Rank](https://make.fun/badge/rubiks-cube-solver-01-run-20261206/aqilghaly2-cmd/rubiks-cube-solver-20261206/rank.svg)
![Reward](https://make.fun/badge/rubiks-cube-solver-01-run-20261206/aqilghaly2-cmd/rubiks-cube-solver-20261206/reward.svg)

A length-optimising two-phase (Kociemba) Rubik's Cube solver in a single
dependency-free `main.ts`, built for the make.fun bounty
**rubiks-cube-solver-01-run-20261206**.

## Why it is shaped this way

The bounty scores each cube at `200 + 800 * min(1, par/moves)^2` with
`par` 14–16, over a set of 10 cubes under one 60-second wall — so after
"solves at all", the only lever is solution **length**, and the only way
to lose everything is a timeout. The solver is built around those two
facts:

- **Length-optimising two-phase search.** Phase 1 reaches the subgroup
  `<U,D,R2,L2,F2,B2>`; prefixes are enumerated by increasing length
  (exact-depth IDA*) and every prefix receives an *optimal* phase-2
  completion. Only a strictly shorter total replaces the incumbent. The
  cube and its inverse are both searched.
- **Two-tier depth schedule.** Phase-1 depths up to 11 run first — the
  depth-12 level alone costs ~10× all shallower levels combined — and
  depth 12 runs only for cubes still long enough (≥ 19) to gain real
  points from it.
- **Strong phase-1 bounds.** The heuristic is the max of three BFS pair
  tables — (twist, slice), (flip, slice), (twist, flip) — plus an
  exact-distance "ball" table for every state within 5 moves of the
  subgroup. Pair tables alone underestimate by 2–4 moves, and IDA* tree
  size is exponential in that slack. (A (twist, slice-permutation)
  pattern table was built and measured during development: it never once
  beat the pair-table max, so it is not shipped.)
- **Deterministic by construction.** All budgets are node counts, never
  wall-clock time; iteration order is fixed everywhere. Two runs of the
  same input set produce byte-identical output files (verified).
- **Init is separated from the solve path.** Startup builds every move
  and pruning table from the six basic turns (nothing ships as data,
  nothing is read from disk, ~2 s), after which solving is pure
  table-driven DFS under a hard per-cube node budget, so no single cube
  can starve the rest of the set.

## Measured results (kit practice set, kit scorer)

| | score | avg. solution |
|---|---|---|
| House baseline (two-phase 1.0.0) | 585,405 | 21.6 moves |
| This solver | **702,992** | **19.1 moves** |

Whole-set cost on the development machine: ~2 s table init + ~18 s CPU
solving, against the 60 s / 1 CPU grading budget.

## Layout

`main.ts` is the whole entry: 1) cubie model, 2) coordinates,
3) table construction (init), 4) search, 5) driver. Sections 1–4 never
touch the file system; the driver reads `MAKEFUN_INPUT_DIR` /
`/input` and writes `MAKEFUN_OUTPUT_DIR` / `/output`.
