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
//       - the search runs on all three two-phase axes (the cube rotated
//         so the R-L or F-B axis plays the U-D role, colours renamed by
//         the same rotation) and on the inverse of each: six views,
//         sharing one incumbent, so a short total found anywhere prunes
//         everywhere;
//       - the schedule per cube is: phase-1 depths up to 11 in every
//         view (cheap), then the depth-12 level (alone ~10x all
//         shallower levels combined) only on the axes whose shallow
//         pass looked most promising and only for cubes still long
//         enough to gain real points from it, then a bounded full-cube
//         IDA* polish that hunts for solutions below the two-phase
//         optimum (every projection table is also an admissible
//         full-cube bound, and the identity lies in the subgroup, so
//         the phase-1 bound applies too);
//       - adjacent same-face moves are merged at the end (free moves).
//   * The phase-1 bound is the max of three BFS pair tables — (twist,
//     slice), (flip, slice), (twist, flip) — plus an exact-distance
//     table for every state within 6 moves of the subgroup (the "ball",
//     1.14M states in an open-addressing hash): pair tables alone
//     underestimate by 2-4 moves and IDA* tree size is exponential in
//     that slack. A (twist, slice-permutation) pattern table was also
//     built and measured: it never once beat the max of the pair
//     tables, so it is not in the shipped solver. A depth-7 ball and
//     the 88M-state corner/edge pattern databases were also measured
//     and rejected: their startup builds cost ~10-60 s of CPU and (for
//     the depth-7 ball) ~400 MB, against a 60 s / 512 MB envelope that
//     must also hold the search itself.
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

/* Cubie -> facelets (exact inverse of fromFacelets). */
function toFacelets(c) {
  const s = new Array(54);
  for (let f = 0; f < 6; f++) s[f * 9 + 4] = 'URFDLB'[f];
  for (let i = 0; i < 8; i++) {
    const cols = CORNER_COLOR[c.cp[i]];
    for (let k = 0; k < 3; k++) s[CORNER_FACELET[i][(c.co[i] + k) % 3]] = cols[k];
  }
  for (let i = 0; i < 12; i++) {
    const cols = EDGE_COLOR[c.ep[i]];
    s[EDGE_FACELET[i][c.eo[i]]] = cols[0];
    s[EDGE_FACELET[i][1 - c.eo[i]]] = cols[1];
  }
  return s.join('');
}

/* ================================================================== */
/* Rotated views. A two-phase search is tied to one axis (the axis of */
/* the quarter-turn faces U/D). Physically rotating the cube makes a  */
/* different axis play that role, and the two-phase optimum differs   */
/* per axis. A view = rotate the facelet string by a rigid rotation   */
/* rho, then rename the colours by the same rotation (the colour that */
/* rotated into face f is renamed to f), which keeps the state legal  */
/* in the standard scheme. A solution of the view maps back by        */
/* renaming each move's face through the inverse rotation; powers are */
/* preserved because rho is a proper rotation. The slot geometry is   */
/* plain 3D coordinates of each facelet (centre position + outward    */
/* normal) in the spec's net layout.                                  */
/* ================================================================== */

const FACE_NORM = [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1]]; // U R F D L B

function faceletSlotPos(face, row, col) {
  switch (face) {
    case 0: return [col - 1, 1, row - 1];    // U
    case 3: return [col - 1, -1, 1 - row];   // D
    case 1: return [1, 1 - row, 1 - col];    // R
    case 4: return [-1, 1 - row, col - 1];   // L
    case 2: return [col - 1, 1 - row, 1];    // F
    case 5: return [1 - col, 1 - row, -1];   // B
  }
}

const FACELET_SLOTS = [];
const FACELET_SLOT_OF = new Map();
for (let f = 0; f < 6; f++) for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) {
  const i = f * 9 + r * 3 + c;
  const p = faceletSlotPos(f, r, c), n = FACE_NORM[f];
  FACELET_SLOTS.push({ p, n });
  FACELET_SLOT_OF.set(p.join(',') + '|' + n.join(','), i);
}

function makeView(rho) {
  // sigma[f] = face that face f's normal rotates to.
  const sigma = FACE_NORM.map((n) => FACE_NORM.findIndex((m) => m.join() === rho(n).join()));
  const invSigma = sigma.map((_, i) => sigma.indexOf(i));
  const moveBack = [];
  for (let m = 0; m < 18; m++) moveBack.push(invSigma[(m / 3) | 0] * 3 + (m % 3));
  const str = (s) => {
    const rot = new Array(54);
    for (let j = 0; j < 54; j++) {
      const sl = FACELET_SLOTS[j];
      rot[FACELET_SLOT_OF.get(rho(sl.p).join(',') + '|' + rho(sl.n).join(','))] = s[j];
    }
    return rot.map((ch) => 'URFDLB'[sigma['URFDLB'.indexOf(ch)]]).join('');
  };
  return { str, moveBack };
}

// Rotation about the F-B axis: the R-L axis becomes the two-phase axis.
const VIEW_Z = makeView(([x, y, z]) => [y, -x, z]);
// Rotation about the R-L axis: the F-B axis becomes the two-phase axis.
const VIEW_X = makeView(([x, y, z]) => [x, -z, y]);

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
let udpermMoveAll, slicepermMoveAll; // same coordinates under all 18 moves (full-cube search)
let pruneTS, pruneFS, pruneTF, pruneCPS, pruneUDPS;
let ballKeys = null, ballDist = null, ballMask = 0; // exact phase-1 distances within BALL_DEPTH of the goal (open-addressing hash)
let tablesReady = false;

function ballGet(key) {
  let i = (key * 2654435761 >>> 0) & ballMask;
  while (true) {
    const k = ballKeys[i];
    if (k === 4294967295) return -1;
    if (k === key) return ballDist[i];
    i = (i + 1) & ballMask;
  }
}

function ballPut(key, d) {
  let i = (key * 2654435761 >>> 0) & ballMask;
  while (ballKeys[i] !== 4294967295) i = (i + 1) & ballMask;
  ballKeys[i] = key;
  ballDist[i] = d;
}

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
  udpermMoveAll = buildMoveTable(N_PERM, udpermRep, (c) => permRank(c.ep.slice(0, 8)), ALL);
  slicepermMoveAll = buildMoveTable(N_SPERM, slicepermRep, (c) => permRank(c.ep.slice(8).map((v) => v - 8)), ALL);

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


const BALL_DEPTH = 6;

/* Exact phase-1 distances for every (twist, flip, slice) state within
   BALL_DEPTH moves of the subgroup, by BFS over the coordinate graph
   (1,138,856 states at depth 6, held in a 2^22-slot open-addressing
   hash: 21 MB instead of a ~100 MB JS Map). Pair pruning tables
   underestimate the true distance by 2-4 moves over most of the space,
   and IDA* tree size is exponential in that slack; inside the ball the
   slack is zero, which collapses the deep part of every phase-1 search
   tree. This one table is worth more than any other single
   optimisation in the solver. */
function buildBall() {
  const cap = 1 << 22;
  ballMask = cap - 1;
  ballKeys = new Uint32Array(cap).fill(4294967295);
  ballDist = new Uint8Array(cap);
  ballPut(SLICE_HOME, 0); // key of (twist 0, flip 0, slice SLICE_HOME)
  let frontier = [[0, 0, SLICE_HOME]];
  for (let d = 1; d <= BALL_DEPTH; d++) {
    const next = [];
    for (const [tw, fl, sl] of frontier) {
      for (let m = 0; m < 18; m++) {
        const ntw = twistMove[tw * 18 + m], nfl = flipMove[fl * 18 + m], nsl = sliceMove[sl * 18 + m];
        const key = (ntw * N_FLIP + nfl) * N_SLICE + nsl;
        if (ballGet(key) < 0) { ballPut(key, d); next.push([ntw, nfl, nsl]); }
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
  // possible (a state deeper than BALL_DEPTH cannot be in the ball).
  if (h <= BALL_DEPTH) {
    const exact = ballGet((tw * N_FLIP + fl) * N_SLICE + sl);
    if (exact >= 0) return exact;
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

/* Full-cube heuristic: every projection table built for the two-phase
   search is also an admissible bound for the FULL problem (a solution
   projects to a path in each projected coordinate graph), and the
   phase-1 distance itself lower-bounds the full distance because the
   identity lies in the subgroup. The max of them all is the strongest
   bound available from these tables. */
function fullHeuristic(tw, fl, sl, cp, up, sp) {
  let h = phase1Heuristic(tw, fl, sl);
  const a = pruneCPS[cp * N_SPERM + sp];
  if (a > h) h = a;
  const b = pruneUDPS[up * N_SPERM + sp];
  if (b > h) h = b;
  return h;
}

const POLISH_MIN = 18;          // only polish cubes still this long
const POLISH_FLOOR = 16;        // never chase a total below this
const POLISH_MAX_SLACK = 7;     // attempt only if target - h(root) <= this
const POLISH_ATTEMPT_CAP = 5000000; // nodes per target depth

/* Polish pass: the two-phase optimum is not the true optimum — optimal
   solutions may leave the subgroup again. This IDA* over the full cube
   looks for any solution of length best.len - 1 (then - 2, ...),
   bounded per attempt in nodes; failure costs the attempt's nodes and
   keeps the incumbent. Fully deterministic (node budgets only). */
function polishCube(cube, best, budget) {
  const tw0 = twistOf(cube.co), fl0 = flipOf(cube.eo), sl0 = sliceOf(cube.ep);
  const [cp0, up0, sp0] = phase2Coords(cube);
  const path = [];
  let found = null;

  function dfs(tw, fl, sl, cp, up, sp, depth, target, prevFace, sub) {
    if (found) return;
    if (++sub.used > sub.cap) throw BUDGET_OUT;
    if (tw === 0 && fl === 0 && sl === SLICE_HOME && cp === 0 && up === 0 && sp === 0) {
      found = path.slice(0, depth);
      return;
    }
    if (depth === target) return;
    if (fullHeuristic(tw, fl, sl, cp, up, sp) > target - depth) return;
    for (let m = 0; m < 18; m++) {
      const face = (m / 3) | 0;
      if (!moveAllowed(face, prevFace)) continue;
      path[depth] = m;
      dfs(twistMove[tw * 18 + m], flipMove[fl * 18 + m], sliceMove[sl * 18 + m],
          cpermMove[cp * 18 + m], udpermMoveAll[up * 18 + m], slicepermMoveAll[sp * 18 + m],
          depth + 1, target, face, sub);
      if (found) return;
    }
  }

  const hRoot = fullHeuristic(tw0, fl0, sl0, cp0, up0, sp0);
  while (best.len > POLISH_FLOOR && budget.used < budget.cap) {
    const target = best.len - 1;
    if (target - hRoot > POLISH_MAX_SLACK) break;
    const sub = { used: 0, cap: Math.min(POLISH_ATTEMPT_CAP, budget.cap - budget.used) };
    found = null;
    try { dfs(tw0, fl0, sl0, cp0, up0, sp0, 0, target, -1, sub); }
    catch (e) { if (e !== BUDGET_OUT) throw e; }
    budget.used += sub.used;
    if (!found) break;
    best.len = found.length;
    best.moves = found;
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

const CUBE_NODE_BUDGET = 17000000;  // per cube, all views and phases
const SET_NODE_BUDGET = 170000000;  // = 10 x per-cube cap: a pure backstop
                                    // that can never starve a later cube of
                                    // its own full budget (an earlier draft
                                    // let the first cubes eat the set budget
                                    // and left the last cubes unanswered)
const PHASE_B_MIN = 19;             // run the expensive depth-12 pass only
                                    // for cubes still at this length or worse
const PHASE_C_MIN = 18;             // depth-13 pass, same gate, and only
const PHASE_C_FRACTION = 0;         // while under this share of the budget
                                    // (0 = disabled: measured as a bad
                                    // spend — ~10x the nodes of depth 12
                                    // for almost no extra length)

function solveCube(cube, setBudget) {
  if (cube.cp.every((v, i) => v === i) && cube.ep.every((v, i) => v === i) &&
      cube.co.every((v) => v === 0) && cube.eo.every((v) => v === 0)) return [];
  const budget = { used: 0, cap: Math.min(CUBE_NODE_BUDGET, setBudget.cap - setBudget.used) };
  const best = { len: 99, moves: null };
  const facelets = toFacelets(cube);
  const ident = [];
  for (let m = 0; m < 18; m++) ident.push(m);
  // The three two-phase axes, each as (view cube, move map back). The
  // inverse of each view is searched as well: six views in total.
  const viewDefs = [
    { cube, map: ident },
    { cube: fromFacelets(VIEW_Z.str(facelets)), map: VIEW_Z.moveBack },
    { cube: fromFacelets(VIEW_X.str(facelets)), map: VIEW_X.moveBack },
  ];
  const runView = (vd, minD1, maxD1) => {
    let foundLen = 99;
    let vb = { len: best.len, moves: null };
    searchView(vd.cube, vb, budget, minD1, maxD1);
    if (vb.moves) { best.len = vb.len; best.moves = vb.moves.map((m) => vd.map[m]); foundLen = vb.len; }
    if (best.len > STOP_TARGET && budget.used < budget.cap) {
      vb = { len: best.len, moves: null };
      searchView(invertCube(vd.cube), vb, budget, minD1, maxD1);
      if (vb.moves) {
        best.len = vb.len;
        best.moves = vb.moves.slice().reverse().map(invertMove).map((m) => vd.map[m]);
        foundLen = vb.len;
      }
    }
    return foundLen;
  };
  // Phase A: phase-1 depths up to 11 in all six views. The incumbent is
  // shared, so once one view posts a short total the remaining views'
  // enumerations prune against it and run cheap. Each axis's phase-A
  // result is recorded: it predicts where the expensive levels pay.
  // Once the incumbent is at 18 the remaining axes are skipped — their
  // phase-A cost buys nothing the deep levels would not decide anyway.
  const axisScore = [99, 99, 99];
  for (let ai = 0; ai < 3; ai++) {
    if (ai > 0 && best.len <= 18) break;
    axisScore[ai] = runView(viewDefs[ai], 0, 11);
    if (best.len <= STOP_TARGET) break;
  }
  // Phase B: the depth-12 level. An exact-depth enumeration costs what
  // it costs regardless of the incumbent (~10x every shallower level
  // combined), so it is spent only on the most promising axes (best
  // phase-A totals first, plain axis winning ties), and only while the
  // cube is still long enough to gain real points from it.
  if (best.len >= PHASE_B_MIN && best.len > STOP_TARGET) {
    const order = [0, 1, 2].sort((a, b) => (axisScore[a] - axisScore[b]) || (a - b));
    for (const ai of order) {
      if (budget.used >= budget.cap) break;
      runView(viewDefs[ai], 12, 12);
      if (best.len < PHASE_B_MIN || best.len <= STOP_TARGET) break;
      if (budget.used >= budget.cap * 0.62) break; // keep reserve for polish
    }
  }
  // Phase C: the depth-13 level, only with real budget headroom left.
  if ((best.len >= PHASE_C_MIN || !best.moves) && best.len > STOP_TARGET &&
      budget.used < budget.cap * PHASE_C_FRACTION) {
    for (const vd of viewDefs) {
      if (budget.used >= budget.cap) break;
      runView(vd, 13, 13);
      if (best.len < PHASE_C_MIN || best.len <= STOP_TARGET) break;
    }
  }
  // Polish: hunt below the two-phase optimum with a full-cube IDA*.
  if (best.moves && best.len >= POLISH_MIN && best.len > STOP_TARGET &&
      budget.cap - budget.used >= 2000000) {
    polishCube(cube, best, budget);
  }
  if (!best.moves) {
    // Nothing at any depth tried (phase-1 distance beyond the schedule
    // in every view): answer the cube with an unrestricted pass on the
    // plain view. Unreachable for this bounty's scramble distribution.
    runView(viewDefs[0], 0, 14);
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
