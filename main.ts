// Nonogram solver — exact line propagation + probing + backtracking search,
// with a deterministic annealing hint for the largest puzzles.
//
// How it solves a puzzle (in order; first success wins):
//   1. Exact line propagation to a fixed point: for every row/column, a
//      forward/backward DP enumerates all block placements consistent with
//      the known cells and fixes every cell all placements agree on.
//   2. Probing (small/medium puzzles only): each unknown cell is tried both
//      ways with propagation; a value that contradicts is ruled out, and
//      cells both trials agree on are fixed. Repeats while it moves.
//   3. Depth-first search with propagation: branch on the first unknown
//      cell of the line with the fewest unknown cells, FILLED first.
//   4. Annealing hint (large puzzles only): a deterministic simulated
//      annealer (fixed-seed xoshiro, block-shift moves, rows always valid)
//      produces a low-cost grid; the search is retried with its values
//      tried first at every branch.
//   5. Fallback: the best partial grid found, unknowns written as '.'.
//
// Determinism: fixed branch order, fixed annealer seed, and every budget
// is a work count (search nodes, probe trials, anneal iterations) — no
// clock, no Math.random, no Date. Two executions write identical bytes.
// Always writes a well-formed '#'/'.' grid of the right size for every
// instance, even when the search budget runs out.
//
// Node 22 erasable TypeScript; Node built-ins only.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---- work budgets (deterministic; sized so the whole set stays well
// ---- inside the 60 s wall even on a slower grader machine) ----
const GLOBAL_NODE_BUDGET = 30000; // search nodes across the whole set
const PLAIN_NODE_CAP = 12000; // per puzzle, phase 3
const HINT_NODE_CAP = 6000; // per puzzle, phase 4
const PROBE_TRIAL_CAP = 40000; // probe trials per puzzle, phase 2
const PROBE_MAX_CELLS = 2500; // only probe puzzles up to this many cells
const ANNEAL_ITERS = 400000; // anneal iterations per large puzzle, phase 4
const ANNEAL_MIN_CELLS = 2500; // only anneal puzzles above this many cells

let nodesUsed = 0;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n').map((l) => l.trim()).filter((l) => l.length > 0);
  const [width, height] = lines[0]!.split(/\s+/).map(Number);
  const clue = (l: string): number[] => (l === '0' ? [] : l.split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

// ---- scratch buffers for the line DP (reused; cleared per call) ----
let S: {
  L: number;
  k: number;
  emptyBefore: Int32Array;
  filledBefore: Int32Array;
  fwd: Uint8Array;
  bwd: Uint8Array;
  canEmpty: Uint8Array;
  fillMark: Int32Array;
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;
} | null = null;

function scratch(L: number, k: number) {
  if (!S || S.L < L || S.k < k) {
    S = {
      L,
      k,
      emptyBefore: new Int32Array(L + 1),
      filledBefore: new Int32Array(L + 1),
      fwd: new Uint8Array((k + 1) * (L + 1)),
      bwd: new Uint8Array((k + 1) * (L + 2)),
      canEmpty: new Uint8Array(L),
      fillMark: new Int32Array(L + 1),
      rowBuf: new Int8Array(256),
      rowOut: new Int8Array(256),
      colBuf: new Int8Array(256),
      colOut: new Int8Array(256),
    };
  }
  return S;
}

/**
 * Solve one line exactly: `line` holds UNKNOWN/FILLED/EMPTY per cell,
 * `clue` the block lengths. Writes the cells every consistent placement
 * agrees on into `out` (UNKNOWN where placements disagree). Returns false
 * when no placement fits (contradiction).
 */
function solveLine(line: Int8Array, clue: number[], out: Int8Array, s: NonNullable<typeof S>): boolean {
  const L = line.length;
  const k = clue.length;
  const { emptyBefore, filledBefore, fwd, bwd, canEmpty, fillMark } = s;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const W1 = L + 1;
  // Scratch is reused across calls with different strides: clear the
  // region this call uses, or stale 1s from another stride pollute the DP.
  fwd.fill(0, 0, (k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = filledBefore[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const st = i - len;
      if (!ok && st >= 0 && emptyBefore[i] - emptyBefore[st] === 0) {
        if (j === 1) ok = fwd[st] === 1;
        else ok = st >= 1 && line[st - 1] !== FILLED && fwd[(j - 1) * W1 + st - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  bwd.fill(0, 0, (k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = filledBefore[L] - filledBefore[i] === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && emptyBefore[e] - emptyBefore[i] === 0) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  for (let c = 0; c < L; c++) {
    canEmpty[c] = 0;
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  fillMark.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let st = 0; st + len <= L; st++) {
      if (emptyBefore[st + len] - emptyBefore[st] !== 0) continue;
      const left = j === 0 ? fwd[st] === 1 : st >= 1 && line[st - 1] !== FILLED && fwd[j * W1 + st - 1] === 1;
      if (!left) continue;
      const e = st + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[st]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

type PropStatus = 'solved' | 'stuck' | 'contradiction';

/** Line propagation to a fixed point on `grid` (mutated in place). Only
 *  the dirty lines are solved; a solved line marks its perpendicular
 *  lines dirty when it changes a cell. */
function propagate(p: Puzzle, grid: Int8Array, rowDirty: Uint8Array, colDirty: Uint8Array): PropStatus {
  const { width: W, height: H } = p;
  const s = scratch(Math.max(W, H), 40);
  const { rowBuf, rowOut, colBuf, colOut } = s;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x]!;
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (!solveLine(rowBuf.subarray(0, W), p.rows[y]!, rowOut.subarray(0, W), s)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x]!;
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x]!;
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (!solveLine(colBuf.subarray(0, H), p.cols[x]!, colOut.subarray(0, H), s)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y]!;
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(p, grid) ? 'solved' : 'contradiction';
}

/** Whether a complete grid satisfies every clue. */
function verify(p: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H } = p;
  const same = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    const got: number[] = [];
    let run = 0;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === FILLED) run++;
      else if (run > 0) {
        got.push(run);
        run = 0;
      }
    }
    if (run > 0) got.push(run);
    if (!same(got, p.rows[y]!)) return false;
  }
  for (let x = 0; x < W; x++) {
    const got: number[] = [];
    let run = 0;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === FILLED) run++;
      else if (run > 0) {
        got.push(run);
        run = 0;
      }
    }
    if (run > 0) got.push(run);
    if (!same(got, p.cols[x]!)) return false;
  }
  return true;
}

/** First unknown cell of the line (row or column) with the fewest unknowns. */
function branchCell(p: Puzzle, grid: Int8Array): number {
  const { width: W, height: H } = p;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

function countUnknown(grid: Int8Array): number {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

/**
 * Depth-first search with propagation. `grid` is mutated to the solution
 * on success. `hint` (a 0/1 grid, or null) orders the two values at each
 * branch. Returns 'solved', 'unsolvable' or 'budget'.
 */
function search(p: Puzzle, grid: Int8Array, hint: Uint8Array | null, nodeCap: number): 'solved' | 'unsolvable' | 'budget' {
  const { width: W, height: H } = p;
  let used = 0;
  const dfs = (g: Int8Array, rd: Uint8Array, cd: Uint8Array): 'solved' | 'unsolvable' | 'budget' => {
    if (++used > nodeCap || ++nodesUsed > GLOBAL_NODE_BUDGET) return 'budget';
    const status = propagate(p, g, rd, cd);
    if (status === 'contradiction') return 'unsolvable';
    if (status === 'solved') return 'solved';
    const cell = branchCell(p, g);
    const y = (cell / W) | 0;
    const x = cell % W;
    const order = hint && hint[cell] === 0 ? [EMPTY, FILLED] : [FILLED, EMPTY];
    for (const v of order) {
      const g2 = g.slice();
      g2[cell] = v;
      const rd2 = new Uint8Array(H);
      const cd2 = new Uint8Array(W);
      rd2[y] = 1;
      cd2[x] = 1;
      const r = dfs(g2, rd2, cd2);
      if (r === 'solved') {
        g.set(g2);
        return 'solved';
      }
      if (r === 'budget') return 'budget';
    }
    return 'unsolvable';
  };
  const rd = new Uint8Array(H).fill(1);
  const cd = new Uint8Array(W).fill(1);
  return dfs(grid, rd, cd);
}

/**
 * Probing: try every unknown cell both ways with propagation; a value
 * that contradicts is ruled out, cells both trials agree on are fixed.
 * Repeats passes while progress is made, within a trial budget.
 * Returns 'solved' | 'stuck' | 'contradiction'. Mutates `grid`.
 */
function probe(p: Puzzle, grid: Int8Array): PropStatus {
  const { width: W, height: H } = p;
  let trials = 0;
  for (let pass = 0; pass < 10; pass++) {
    let moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (trials >= PROBE_TRIAL_CAP) return 'stuck';
      const y = (cell / W) | 0;
      const x = cell % W;
      const tryValue = (v: number): { grid: Int8Array; status: PropStatus } => {
        const g = grid.slice();
        g[cell] = v;
        const rd = new Uint8Array(H);
        const cd = new Uint8Array(W);
        rd[y] = 1;
        cd[x] = 1;
        return { grid: g, status: propagate(p, g, rd, cd) };
      };
      trials++;
      const a = tryValue(FILLED);
      if (a.status === 'solved') {
        grid.set(a.grid);
        return 'solved';
      }
      trials++;
      const b = tryValue(EMPTY);
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return 'solved';
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        moved = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        moved = true;
      } else {
        let changed = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          moved = true;
          const rd = new Uint8Array(H).fill(1);
          const cd = new Uint8Array(W).fill(1);
          const r = propagate(p, grid, rd, cd);
          if (r !== 'stuck') return r;
        }
      }
      if (trials >= PROBE_TRIAL_CAP) return 'stuck';
    }
    if (!moved) break;
    const rd = new Uint8Array(H).fill(1);
    const cd = new Uint8Array(W).fill(1);
    const r = propagate(p, grid, rd, cd);
    if (r !== 'stuck') return r;
  }
  return countUnknown(grid) === 0 ? (verify(p, grid) ? 'solved' : 'contradiction') : 'stuck';
}

// ---- deterministic annealer (fixed-seed xoshiro128**) ----
// Rows always satisfy their clues (gap-vector representation); the cost
// is the sum over columns of a block-difference measure; moves shift one
// block by one cell inside its row. Used only as a search hint.
function rngFrom(seed: number) {
  let a = seed >>> 0;
  let b = (seed ^ 0x9e3779b9) >>> 0;
  let c = (seed ^ 0x85ebca6b) >>> 0;
  let d = (seed ^ 0xc2b2ae35) >>> 0;
  if ((a | b | c | d) === 0) a = 1;
  const rotl = (x: number, k: number): number => (x << k) | (x >>> (32 - k));
  return {
    u32(): number {
      const res = Math.imul(rotl(Math.imul(b, 5), 7), 9) >>> 0;
      const t = b << 9;
      const cc = c ^ a;
      const dd = d ^ b;
      const nb = b ^ cc;
      const na = a ^ dd;
      c = cc ^ t;
      d = rotl(dd, 11);
      a = na;
      b = nb;
      return res;
    },
    int(lo: number, hi: number): number {
      return lo + (this.u32() % (hi - lo + 1));
    },
    float(): number {
      return this.u32() / 4294967296;
    },
  };
}

function anneal(p: Puzzle, seed: number, maxIter: number): Uint8Array {
  const { width: W, height: H, rows, cols } = p;
  const rng = rngFrom(seed);
  const gaps: number[][] = [];
  const grid = new Uint8Array(W * H);
  const placeRow = (y: number): void => {
    const b = rows[y]!;
    let x = 0;
    const g = gaps[y]!;
    for (let j = 0; j < b.length; j++) {
      x += g[j]!;
      for (let t = 0; t < b[j]!; t++) grid[y * W + x + t] = 1;
      x += b[j]!;
    }
  };
  const randomGaps = (y: number): void => {
    const b = rows[y]!;
    const k = b.length;
    let sumB = 0;
    for (const v of b) sumB += v;
    let slack = W - sumB - (k > 0 ? k - 1 : 0);
    const g = new Array<number>(k + 1).fill(0);
    for (let j = 0; j <= k; j++) {
      if (j === k) {
        g[j] = slack;
        break;
      }
      const v = slack > 0 ? rng.int(0, slack) : 0;
      g[j] = v + (j > 0 ? 1 : 0); // separators between blocks need >= 1
      slack -= v;
    }
    gaps[y] = g;
    for (let x = 0; x < W; x++) grid[y * W + x] = 0;
    placeRow(y);
  };
  const colCost = (x: number): number => {
    const T = cols[x]!;
    const A: number[] = [];
    let run = 0;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === 1) run++;
      else if (run > 0) {
        A.push(run);
        run = 0;
      }
    }
    if (run > 0) A.push(run);
    let cost = 0;
    const m = Math.min(A.length, T.length);
    for (let j = 0; j < m; j++) cost += Math.abs(A[j]! - T[j]!);
    if (A.length > T.length) {
      for (let j = m; j < A.length; j++) cost += A[j]!;
      cost += 5 * (A.length - T.length);
    } else if (T.length > A.length) {
      for (let j = m; j < T.length; j++) cost += T[j]!;
      cost += 5 * (T.length - A.length);
    }
    return cost;
  };
  const totalCost = (): number => {
    let c = 0;
    for (let x = 0; x < W; x++) c += colCost(x);
    return c;
  };
  for (let y = 0; y < H; y++) randomGaps(y);
  let cost = totalCost();
  let best = cost;
  let bestSince = 0;
  const bestGrid = grid.slice();
  for (let it = 0; it < maxIter; it++) {
    if (cost === 0) break;
    const T = 2.0 * Math.pow(0.01, it / maxIter) + 0.02;
    const y = rng.int(0, H - 1);
    const b = rows[y]!;
    const k = b.length;
    if (k === 0) continue;
    const j = rng.int(0, k - 1);
    const dir = rng.int(0, 1) === 0 ? -1 : 1;
    const g = gaps[y]!;
    const minLeft = j === 0 ? 0 : 1;
    const minRight = j === k - 1 ? 0 : 1;
    if (dir < 0 && g[j]! <= minLeft) continue;
    if (dir > 0 && g[j + 1]! <= minRight) continue;
    let s = 0;
    for (let t = 0; t < j; t++) s += g[t]! + b[t]!;
    s += g[j]!;
    const xOut = dir < 0 ? s + b[j]! - 1 : s;
    const xIn = dir < 0 ? s - 1 : s + b[j]!;
    const cBefore = colCost(xOut) + colCost(xIn);
    grid[y * W + xOut] = 0;
    grid[y * W + xIn] = 1;
    g[j] = g[j]! + (dir < 0 ? -1 : 1);
    g[j + 1] = g[j + 1]! + (dir < 0 ? 1 : -1);
    const cAfter = colCost(xOut) + colCost(xIn);
    const delta = cAfter - cBefore;
    if (delta <= 0 || rng.float() < Math.exp(-delta / T)) {
      cost += delta;
    } else {
      grid[y * W + xOut] = 1;
      grid[y * W + xIn] = 0;
      g[j] = g[j]! + (dir < 0 ? 1 : -1);
      g[j + 1] = g[j + 1]! + (dir < 0 ? -1 : 1);
    }
    if (cost < best) {
      best = cost;
      bestSince = it;
      bestGrid.set(grid);
    }
    if (it - bestSince > 80000) {
      for (let yy = 0; yy < H; yy++) randomGaps(yy);
      cost = totalCost();
      best = cost;
      bestSince = it;
      bestGrid.set(grid);
    }
  }
  return bestGrid;
}

/** Solve one puzzle; always returns a complete grid (unknowns become '.'). */
function solvePuzzle(p: Puzzle): Int8Array {
  const cells = p.width * p.height;
  const grid = new Int8Array(cells);
  // Phase 1: propagation.
  const rd = new Uint8Array(p.height).fill(1);
  const cd = new Uint8Array(p.width).fill(1);
  let status = propagate(p, grid, rd, cd);
  if (status === 'solved') return grid;
  // Phase 2: probing (small/medium puzzles only).
  if (status === 'stuck' && cells <= PROBE_MAX_CELLS) {
    status = probe(p, grid);
    if (status === 'solved') return grid;
  }
  // Phase 3: plain DFS (small/medium puzzles only — for large puzzles it
  // burns the shared budget without ever finishing, so skip it there).
  if (status === 'stuck' && cells < ANNEAL_MIN_CELLS) {
    const g = grid.slice();
    if (search(p, g, null, PLAIN_NODE_CAP) === 'solved') return g;
  }
  // Phase 4: annealing hint + hint-guided DFS (large puzzles only).
  if (cells >= ANNEAL_MIN_CELLS && nodesUsed < GLOBAL_NODE_BUDGET) {
    const hint = anneal(p, 0x12345678, ANNEAL_ITERS);
    const g = grid.slice();
    if (search(p, g, hint, HINT_NODE_CAP) === 'solved') return g;
  }
  // Fallback: best partial grid, unknowns written as empty.
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) grid[i] = EMPTY;
  return grid;
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const lines: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let s = '';
    for (let x = 0; x < p.width; x++) s += grid[y * p.width + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = solvePuzzle(puzzle);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
