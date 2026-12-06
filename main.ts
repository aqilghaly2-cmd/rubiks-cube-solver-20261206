// Rubik's Cube solver for make.fun's rubiks-cube-solver-01-run-20261206.
//
// Design (built for this bounty's scoring, not for elegance):
//   * A run answers 10 scrambled cubes under ONE 60 s wall. The previous
//     run of this bounty died on a grading timeout, so everything here is
//     budgeted in NODE COUNTS, never in wall-clock time: two executions
//     expand exactly the same search trees and write byte-identical files.
//   * Points per cube are 200 + 800 * min(1, par/moves)^2 with par 14..16,
//     so the only lever after "solves at all" is solution LENGTH. The
//     solver is a length-optimising two-phase (Kociemba) search:
//       - phase 1 reaches the subgroup <U,D,R2,L2,F2,B2> (all cubies
//         oriented, slice edges home); phase-1 prefixes are enumerated
//         by increasing length (exact-depth IDA*), and every prefix gets
//         an OPTIMAL phase-2 completion — only a strictly shorter total
//         replaces the incumbent;
//       - the cube and its inverse are both searched (two views);
//       - the search runs in two phases per cube: depths up to 11 first
//         (cheap — the depth-12 level alone costs ~10x all shallower
//         levels combined), then the depth-12 level only for cubes
//         still long enough to gain real points from it;
//       - adjacent same-face moves are merged at the end (free moves).
//   * The phase-1 bound is the max of three BFS pair tables — (twist,
//     slice), (flip, slice), (twist, flip) — plus an exact-distance
//     table for every state within 5 moves of the subgroup (the "ball"):
//     pair tables alone underestimate by 2-4 moves and IDA* tree size is
//     exponential in that slack. A (twist, slice-permutation) pattern
//     table was also built and measured: it never once beat the max of
//     the pair tables, so it is not in the shipped solver.
//   * Startup builds all move and pruning tables from the six basic turns
//     (nothing ships as data, nothing is read from disk); the per-solve
//     path after that is pure table-driven DFS, so init cost is paid once
//     and the search itself is capped hard.
//
// Layout: 1 cubie model · 2 coordinates · 3 tables (init) · 4 search ·
// 5 driver. Sections 1-4 never touch the file system.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

/* ================================================================== */
/* 1. Cubie model. Corners URF UFL ULB UBR DFR DLF DBL DRB (0..7),     */
/*    edges UR UF UL UB DR DF DL DB FR FL BL BR (0..11). A move is     */
/*    face * 3 + power (0 quarter, 1 half, 2 counter-quarter), faces   */
/*    U R F D L B numbered 0..5. Multiplication follows the spec:      */
/*    (a after b)[to] = a[b[to]] on permutations, orientations add.    */
/* ================================================================== */

const BASIC = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // U
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // R
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] }, // F
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // D
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }, // L
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] }, // B
];

function multiply(a, b) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let to = 0; to < 8; to++) {
    const from = b.cp[to];
    cp[to] = a.cp[from];
    co[to] = (a.co[from] + b.co[to]) % 3;
  }
  for (let to = 0; to < 12; to++) {
    const from = b.ep[to];
    ep[to] = a.ep[from];
    eo[to] = (a.eo[from] + b.eo[to]) % 2;
  }
  return { cp, co, ep, eo };
}

const IDENTITY = { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };

// MOVES[m] is the cubie of move m (face * 3 + power).
const MOVES = [];
for (let f = 0; f < 6; f++) {
  let cur = IDENTITY;
  for (let p = 0; p < 3; p++) { cur = multiply(cur, BASIC[f]); MOVES.push(cur); }
}

function applyMoves(cube, moves) {
  let c = cube;
  for (const m of moves) c = multiply(c, MOVES[m]);
  return c;
}

function invertCube(c) {
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) { cp[c.cp[i]] = i; co[c.cp[i]] = (3 - c.co[i]) % 3; }
  for (let i = 0; i < 12; i++) { ep[c.ep[i]] = i; eo[c.ep[i]] = c.eo[i]; }
  return { cp, co, ep, eo };
}

const invertMove = (m) => { const p = m % 3; return m - p + (p === 1 ? 1 : p === 0 ? 2 : 0); };
const moveName = (m) => 'URFDLB'[(m / 3) | 0] + ['', '2', "'"][m % 3];

/* Facelets -> cubie, per the spec's net (faces U R F D L B, 9 each). */
const CORNER_FACELET = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
const EDGE_FACELET = [
  [5, 10], [7, 19], [3, 37], [1, 46], [32, 16], [28, 25],
  [30, 43], [34, 52], [23, 12], [21, 41], [50, 39], [48, 14],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

function fromFacelets(s) {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  const cp = new Array(8), co = new Array(8), ep = new Array(12), eo = new Array(12);
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const want = s[CORNER_FACELET[i][ori]] + s[CORNER_FACELET[i][(ori + 1) % 3]] + s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.indexOf(want);
    if (j < 0) return null;
    cp[i] = j; co[i] = ori;
  }
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]], b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.indexOf(a + b), o = 0;
    if (j < 0) { j = EDGE_COLOR.indexOf(b + a); o = 1; }
    if (j < 0) return null;
    ep[i] = j; eo[i] = o;
  }
  return { cp, co, ep, eo };
}

/* ================================================================== */
/* 2. Coordinates. twist 0..2186, flip 0..2047, slice 0..494 (which    */
/*    positions hold the four slice edges FR FL BL BR), and inside     */
/*    the phase-2 subgroup: corner permutation 0..40319, UD-edge       */
/*    permutation 0..40319, slice-edge permutation 0..23.              */
/* ================================================================== */

const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880, 3628800, 39916800, 479001600];
const BINOM = [];
for (let n = 0; n <= 12; n++) { BINOM.push([]); for (let k = 0; k <= 12; k++) BINOM[n].push(k > n ? 0 : FACT[n] / (FACT[k] * FACT[n - k])); }

function twistOf(co) { let x = 0; for (let i = 0; i < 7; i++) x = x * 3 + co[i]; return x; }
function flipOf(eo) { let x = 0; for (let i = 0; i < 11; i++) x = x * 2 + eo[i]; return x; }

function sliceOf(ep) {
  let x = 0, k = 0;
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) { k++; x += BINOM[i][k]; }
  return x;
}

// The colex code of the home arrangement (slice edges in positions
// 8..11) is 494, not 0: every goal test and BFS seed must use this.
const SLICE_HOME = sliceOf(IDENTITY.ep);


function permRank(p) {
  const n = p.length;
  let x = 0;
  for (let i = 0; i < n; i++) {
    let c = 0;
    for (let j = i + 1; j < n; j++) if (p[j] < p[i]) c++;
    x += c * FACT[n - 1 - i];
  }
  return x;
}

function permUnrank(x, n) {
  const p = [], avail = [];
  for (let i = 0; i < n; i++) avail.push(i);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i], idx = (x / f) | 0;
    x -= idx * f;
    p.push(avail.splice(idx, 1)[0]);
  }
  return p;
}

/* Representative cubies for coordinate -> move-table generation. */
function twistRep(coord) {
  // The representative must be a legal cubie: the eighth corner's twist is
  // forced by the other seven (twists sum to 0 mod 3). Move transitions
  // read it (e.g. B sends corner 7 to position 3), so a placeholder 0
  // would corrupt the table.
  const co = new Array(8).fill(0);
  let x = coord, sum = 0;
  for (let i = 6; i >= 0; i--) { co[i] = x % 3; sum += co[i]; x = (x / 3) | 0; }
  co[7] = (3 - (sum % 3)) % 3;
  return { cp: IDENTITY.cp, co, ep: IDENTITY.ep, eo: IDENTITY.eo };
}
function flipRep(coord) {
  // Same: the twelfth edge's flip is forced (flips sum to 0 mod 2).
  const eo = new Array(12).fill(0);
  let x = coord, sum = 0;
  for (let i = 10; i >= 0; i--) { eo[i] = x % 2; sum += eo[i]; x = (x / 2) | 0; }
  eo[11] = sum % 2;
  return { cp: IDENTITY.cp, co: IDENTITY.co, ep: IDENTITY.ep, eo };
}
function sliceRep(coord) {
  // Colex decode: positions q0<q1<q2<q3 of the slice edges.
  const q = [0, 0, 0, 0];
  let x = coord;
  for (let k = 4; k >= 1; k--) {
    let p = k - 1;
    while (BINOM[p + 1][k] <= x) p++;
    q[k - 1] = p;
    x -= BINOM[p][k];
  }
  const ep = new Array(12);
  let ud = 0, sl = 0;
  for (let i = 0; i < 12; i++) ep[i] = (q.includes(i)) ? 8 + sl++ : ud++;
  return { cp: IDENTITY.cp, co: IDENTITY.co, ep, eo: IDENTITY.eo };
}
function cpermRep(coord) {
  return { cp: permUnrank(coord, 8), co: IDENTITY.co, ep: IDENTITY.ep, eo: IDENTITY.eo };
}
function udpermRep(coord) {
  return { cp: IDENTITY.cp, co: IDENTITY.co, ep: permUnrank(coord, 8).concat([8, 9, 10, 11]), eo: IDENTITY.eo };
}
function slicepermRep(coord) {
  return { cp: IDENTITY.cp, co: IDENTITY.co, ep: [0, 1, 2, 3, 4, 5, 6, 7].concat(permUnrank(coord, 4).map((v) => v + 8)), eo: IDENTITY.eo };
}

/* ================================================================== */
/* 3. Tables, built once at startup: move tables per coordinate and   */
/*    BFS pruning (exact distance) tables for the coordinate pairs.   */
/* ================================================================== */

const N_TWIST = 2187, N_FLIP = 2048, N_SLICE = 495, N_PERM = 40320, N_SPERM = 24;
const PHASE2_MOVES = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16]; // U U2 U' D D2 D' R2 L2 F2 B2

let twistMove, flipMove, sliceMove, cpermMove, udpermMove, slicepermMove;
let pruneTS, pruneFS, pruneTF, pruneCPS, pruneUDPS;
let ball1 = null; // exact phase-1 distances within BALL_DEPTH of the goal
let tablesReady = false;

function buildMoveTable(size, rep, extract, moves) {
  // multiply() into a reused scratch cubie: table building performs over
  // a million multiplications, and allocating four arrays for each one
  // would dominate startup time.
  const t = new Uint16Array(size * 18);
  const s = { cp: new Array(8), co: new Array(8), ep: new Array(12), eo: new Array(12) };
  for (let c = 0; c < size; c++) {
    const cube = rep(c);
    for (const m of moves) {
      const M = MOVES[m];
      for (let to = 0; to < 8; to++) { const f = M.cp[to]; s.cp[to] = cube.cp[f]; s.co[to] = (cube.co[f] + M.co[to]) % 3; }
      for (let to = 0; to < 12; to++) { const f = M.ep[to]; s.ep[to] = cube.ep[f]; s.eo[to] = (cube.eo[f] + M.eo[to]) % 2; }
      t[c * 18 + m] = extract(s);
    }
  }
  return t;
}

function buildPrune(size, seed, stepInto) {
  const dist = new Int8Array(size).fill(-1);
  const queue = new Int32Array(size);
  const buf = new Int32Array(18);
  let head = 0, tail = 0;
  dist[seed] = 0;
  queue[tail++] = seed;
  while (head < tail) {
    const cur = queue[head++];
    const d = dist[cur] + 1;
    const n = stepInto(cur, buf);
    for (let i = 0; i < n; i++) {
      const nxt = buf[i];
      if (dist[nxt] < 0) { dist[nxt] = d; queue[tail++] = nxt; }
    }
  }
  return dist;
}

function initTables() {
  if (tablesReady) return;
  const ALL = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17];
  twistMove = buildMoveTable(N_TWIST, twistRep, (c) => twistOf(c.co), ALL);
  flipMove = buildMoveTable(N_FLIP, flipRep, (c) => flipOf(c.eo), ALL);
  sliceMove = buildMoveTable(N_SLICE, sliceRep, (c) => sliceOf(c.ep), ALL);
  cpermMove = buildMoveTable(N_PERM, cpermRep, (c) => permRank(c.cp), ALL);
  udpermMove = buildMoveTable(N_PERM, udpermRep, (c) => permRank(c.ep.slice(0, 8)), PHASE2_MOVES);
  slicepermMove = buildMoveTable(N_SPERM, slicepermRep, (c) => permRank(c.ep.slice(8).map((v) => v - 8)), PHASE2_MOVES);

  pruneTS = buildPrune(N_TWIST * N_SLICE, SLICE_HOME, (cur, buf) => {
    const tw = (cur / N_SLICE) | 0, sl = cur % N_SLICE;
    for (let m = 0; m < 18; m++) buf[m] = twistMove[tw * 18 + m] * N_SLICE + sliceMove[sl * 18 + m];
    return 18;
  });
  pruneFS = buildPrune(N_FLIP * N_SLICE, SLICE_HOME, (cur, buf) => {
    const fl = (cur / N_SLICE) | 0, sl = cur % N_SLICE;
    for (let m = 0; m < 18; m++) buf[m] = flipMove[fl * 18 + m] * N_SLICE + sliceMove[sl * 18 + m];
    return 18;
  });
  pruneTF = buildPrune(N_TWIST * N_FLIP, 0, (cur, buf) => {
    const tw = (cur / N_FLIP) | 0, fl = cur % N_FLIP;
    for (let m = 0; m < 18; m++) buf[m] = twistMove[tw * 18 + m] * N_FLIP + flipMove[fl * 18 + m];
    return 18;
  });
  pruneCPS = buildPrune(N_PERM * N_SPERM, 0, (cur, buf) => {
    const cp = (cur / N_SPERM) | 0, sp = cur % N_SPERM;
    for (let i = 0; i < PHASE2_MOVES.length; i++) { const m = PHASE2_MOVES[i]; buf[i] = cpermMove[cp * 18 + m] * N_SPERM + slicepermMove[sp * 18 + m]; }
    return PHASE2_MOVES.length;
  });
  pruneUDPS = buildPrune(N_PERM * N_SPERM, 0, (cur, buf) => {
    const up = (cur / N_SPERM) | 0, sp = cur % N_SPERM;
    for (let i = 0; i < PHASE2_MOVES.length; i++) { const m = PHASE2_MOVES[i]; buf[i] = udpermMove[up * 18 + m] * N_SPERM + slicepermMove[sp * 18 + m]; }
    return PHASE2_MOVES.length;
  });
  buildBall();
  tablesReady = true;
}


const BALL_DEPTH = 5;

/* Exact phase-1 distances for every (twist, flip, slice) state within
   BALL_DEPTH moves of the subgroup, by BFS over the coordinate graph.
   Pair pruning tables underestimate the true distance by 2-4 moves over
   most of the space, and IDA* tree size is exponential in that slack;
   inside the ball the slack is zero, which collapses the deep part of
   every phase-1 search tree. This one table is worth more than any
   other single optimisation in the solver. */
function buildBall() {
  ball1 = new Map();
  ball1.set(SLICE_HOME, 0); // key of (twist 0, flip 0, slice SLICE_HOME)
  let frontier = [[0, 0, SLICE_HOME]];
  for (let d = 1; d <= BALL_DEPTH; d++) {
    const next = [];
    for (const [tw, fl, sl] of frontier) {
      for (let m = 0; m < 18; m++) {
        const ntw = twistMove[tw * 18 + m], nfl = flipMove[fl * 18 + m], nsl = sliceMove[sl * 18 + m];
        const key = (ntw * N_FLIP + nfl) * N_SLICE + nsl;
        if (!ball1.has(key)) { ball1.set(key, d); next.push([ntw, nfl, nsl]); }
      }
    }
    frontier = next;
  }
}

/* ================================================================== */
/* 4. Search. All budgets are node counts in a shared budget object;   */
/*    exhausting a budget throws BUDGET_OUT and unwinds to the caller, */
/*    which keeps whatever incumbent it already has. Iteration order  */
/*    is fixed everywhere: the search is fully deterministic.          */
/* ================================================================== */

const BUDGET_OUT = { budget: true };
const STOP_TARGET = 15;      // a solution this short ends the cube's search
const P2_NODE_CAP = 60000;   // per phase-1 prefix, phase-2 completion cap

// Opposite faces commute, so one canonical order (lower face number
// second) represents every sequence class: skip a move whose face is the
// previous move's, or the previous move's opposite with a smaller face.
function moveAllowed(face, prevFace) {
  if (prevFace < 0) return true;
  if (face === prevFace) return false;
  const opp = prevFace < 3 ? prevFace + 3 : prevFace - 3;
  return !(face === opp && face < prevFace);
}

function phase1Heuristic(tw, fl, sl) {
  let h = pruneTS[tw * N_SLICE + sl];
  const b = pruneFS[fl * N_SLICE + sl];
  if (b > h) h = b;
  const c = pruneTF[tw * N_FLIP + fl];
  if (c > h) h = c;
  // The exact ball is only consulted when the pair bounds leave it
  // possible (a state deeper than BALL_DEPTH cannot be in the ball);
  // the Map lookup is the most expensive operation in the node loop.
  if (h <= BALL_DEPTH) {
    const exact = ball1.get((tw * N_FLIP + fl) * N_SLICE + sl);
    if (exact !== undefined) return exact;
  }
  return h;
}

function phase2Coords(cube) {
  return [
    permRank(cube.cp),
    permRank(cube.ep.slice(0, 8)),
    permRank(cube.ep.slice(8).map((v) => v - 8)),
  ];
}

function phase2Heuristic(cp, up, sp) {
  const a = pruneCPS[cp * N_SPERM + sp], b = pruneUDPS[up * N_SPERM + sp];
  return a > b ? a : b;
}

/* Optimal phase-2 completion of a subgroup state, at most `limit` moves:
   IDA* over the phase-2 coordinates from the pair-table lower bound up.
   Returns the move list, or null when none fits within limit/budget. */
function solvePhase2(cube, limit, budget) {
  const [cp0, up0, sp0] = phase2Coords(cube);
  const lb = phase2Heuristic(cp0, up0, sp0);
  const path = [];
  let found = null;

  function dfs(cp, up, sp, depth, maxDepth, prevFace) {
    if (found) return;
    if (++budget.used > budget.cap) throw BUDGET_OUT;
    if (cp === 0 && up === 0 && sp === 0) { found = path.slice(0, depth); return; }
    if (depth === maxDepth) return;
    if (phase2Heuristic(cp, up, sp) > maxDepth - depth) return;
    for (const m of PHASE2_MOVES) {
      const face = (m / 3) | 0;
      if (!moveAllowed(face, prevFace)) continue;
      path[depth] = m;
      dfs(cpermMove[cp * 18 + m], udpermMove[up * 18 + m], slicepermMove[sp * 18 + m], depth + 1, maxDepth, face);
      if (found) return;
    }
  }

  for (let d = lb; d <= limit && !found; d++) {
    try { dfs(cp0, up0, sp0, 0, d, -1); } catch (e) { if (e !== BUDGET_OUT) throw e; return null; }
  }
  return found;
}

/* One view of the optimising search: enumerate phase-1 prefixes by
   increasing length (exact-depth IDA*, so the heuristic bound is always
   tight against the remaining depth), take only the FIRST entry into
   the subgroup along each path, and complete each prefix optimally in
   phase 2. Only a strictly shorter total replaces the incumbent `best`.
   The enumeration is affordable because the exact-distance ball table
   keeps the heuristic slack near zero in the deep part of the tree. */
function searchView(cube, best, budget, minD1, maxD1) {
  const tw0 = twistOf(cube.co), fl0 = flipOf(cube.eo), sl0 = sliceOf(cube.ep);
  const h1 = phase1Heuristic(tw0, fl0, sl0);
  const path = [];

  // Exact-depth enumeration: a candidate is a sequence of length exactly
  // maxDepth that ends in the subgroup. Sequences that pass through the
  // subgroup earlier and leave again are included — cutting every path
  // at its FIRST entry (tried in an earlier draft) makes the search
  // incomplete for the two-phase optimum, because the best split point
  // of a solution is not always the first time it touches the subgroup.
  function dfs1(tw, fl, sl, depth, maxDepth, prevFace) {
    if (++budget.used > budget.cap) throw BUDGET_OUT;
    const h = phase1Heuristic(tw, fl, sl);
    if (h > maxDepth - depth) return;
    if (depth === maxDepth) {
      if (h === 0) onPrefix(path.slice(0, depth));
      return;
    }
    for (let m = 0; m < 18; m++) {
      const face = (m / 3) | 0;
      if (!moveAllowed(face, prevFace)) continue;
      path[depth] = m;
      dfs1(twistMove[tw * 18 + m], flipMove[fl * 18 + m], sliceMove[sl * 18 + m], depth + 1, maxDepth, face);
      if (best.len <= STOP_TARGET) return;
    }
  }

  function onPrefix(prefix) {
    const state = applyMoves(cube, prefix);
    const [cp, up, sp] = phase2Coords(state);
    const lb2 = phase2Heuristic(cp, up, sp);
    if (prefix.length + lb2 >= best.len) return;
    const sub = { used: 0, cap: P2_NODE_CAP };
    const before = budget.used;
    const p2 = solvePhase2(state, best.len - prefix.length - 1, sub);
    budget.used = before + sub.used;
    if (p2 && prefix.length + p2.length < best.len) {
      best.len = prefix.length + p2.length;
      best.moves = prefix.concat(p2);
    }
  }

  for (let d1 = Math.max(h1, minD1); d1 <= maxD1; d1++) {
    if (d1 >= best.len) break;
    try { dfs1(tw0, fl0, sl0, 0, d1, -1); } catch (e) { if (e !== BUDGET_OUT) throw e; return; }
    if (best.len <= STOP_TARGET || best.len <= d1 + 1) break;
  }
}

/* Merge adjacent same-face moves (quarter+half = counter-quarter, etc). */
function mergeMoves(moves) {
  const out = [];
  for (const m of moves) {
    const face = (m / 3) | 0, power = m % 3;
    const last = out[out.length - 1];
    if (last !== undefined && ((last / 3) | 0) === face) {
      const sum = ((last % 3) + 1 + (power + 1)) % 4; // quarter counts: power+1
      out.pop();
      if (sum !== 0) out.push(face * 3 + (sum - 1));
    } else out.push(m);
  }
  return out;
}

const CUBE_NODE_BUDGET = 25000000;  // per cube, all views and phases
const SET_NODE_BUDGET = 250000000;  // = 10 x per-cube cap: a pure backstop
                                    // that can never starve a later cube of
                                    // its own full budget (an earlier draft
                                    // let the first cubes eat the set budget
                                    // and left the last cubes unanswered)
const PHASE_B_MIN = 19;             // run the expensive depth-12 pass only
                                    // for cubes still at this length or worse

function solveCube(cube, setBudget) {
  if (cube.cp.every((v, i) => v === i) && cube.ep.every((v, i) => v === i) &&
      cube.co.every((v) => v === 0) && cube.eo.every((v) => v === 0)) return [];
  const budget = { used: 0, cap: Math.min(CUBE_NODE_BUDGET, setBudget.cap - setBudget.used) };
  const best = { len: 99, moves: null };
  const invCube = invertCube(cube);
  const runView = (vc, inv, minD1, maxD1) => {
    const before = best.moves;
    searchView(vc, best, budget, minD1, maxD1);
    if (inv && best.moves && best.moves !== before) {
      // The incumbent now belongs to the inverse view: map it back.
      best.moves = best.moves.slice().reverse().map(invertMove);
    }
  };
  // Phase A: phase-1 depths up to 11 in both views. Measured on the
  // practice set this is ~1.5M nodes per cube and already produces
  // near-final lengths; the depth-12 level alone costs ~10x more than
  // every shallower level combined.
  runView(cube, false, 0, 11);
  if (best.len > STOP_TARGET && budget.used < budget.cap) runView(invCube, true, 0, 11);
  // Phase B: the depth-12 level, only for cubes whose length still
  // leaves real points on the table.
  if (best.moves && best.len >= PHASE_B_MIN && best.len > STOP_TARGET && budget.used < budget.cap) {
    runView(cube, false, 12, 12);
    if (best.len >= PHASE_B_MIN && best.len > STOP_TARGET && budget.used < budget.cap) runView(invCube, true, 12, 12);
  } else if (!best.moves) {
    // Phase A found nothing (phase-1 distance 12): go straight to 12.
    runView(cube, false, 12, 12);
    if (!best.moves && budget.used < budget.cap) runView(invCube, true, 12, 12);
  }
  setBudget.used += budget.used;
  if (!best.moves) return []; // unreachable in practice: phase A completes
  return mergeMoves(best.moves);
}

/* ================================================================== */
/* 5. Driver: read every instance, solve, write solution.txt.         */
/* ================================================================== */

function main() {
  initTables();
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const setBudget = { used: 0, cap: SET_NODE_BUDGET };
  for (const id of readdirSync(I).sort()) {
    let moves = [];
    try {
      const cube = fromFacelets(readFileSync(join(I, id, 'cube.txt'), 'utf8').trim());
      if (cube) moves = solveCube(cube, setBudget);
    } catch { moves = []; }
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), moves.map(moveName).join(' ') + (moves.length ? '\n' : '\n'));
  }
}

if (!process.env.MAKEFUN_LIB) main();

export { initTables, fromFacelets, solveCube, applyMoves, invertCube, mergeMoves, moveName, IDENTITY };
export const internals = {
  MOVES, multiply, twistOf, flipOf, sliceOf, permRank, phase2Coords, PHASE2_MOVES,
  tables: () => ({ twistMove, flipMove, sliceMove, cpermMove, udpermMove, slicepermMove, pruneTS, pruneFS, pruneTF, pruneCPS, pruneUDPS }),
};
