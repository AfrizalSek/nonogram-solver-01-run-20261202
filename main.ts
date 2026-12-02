// Nonogram solver v3, written from scratch for make.fun nonogram-solver-01.
// Algorithm: exact DP line solving (forward/backward feasibility over block
// placements) + incremental propagation + full-sweep probing at the root
// (try both values of an unknown cell; a contradiction on one side forces
// the other) + depth-first search with lookahead branching (branch on the
// cell whose worse trial settles the most cells). v3 adds: (1) branch-line
// ordering by placement count (counting DP over the same forward table,
// cached per puzzle) instead of unknown count; (2) a cache of line-solve
// results keyed by (clue, line contents), per puzzle; (3) rebalanced
// node/work/probe budgets — probing was eating most of the large-puzzle
// budget for ~1 cell, so large puzzles get fewer probes and the work goes
// to DFS, medium puzzles get more work. Fully deterministic: branch order
// and every budget are fixed counts of work, never wall-clock time. No
// Date.now(), no Math.random() anywhere in the solver path.
// Unsolved puzzles are answered with their partial grid in valid format
// (0 points for that instance) — never left unanswered, never spun past
// the wall budget: every budget is a deterministic work count.
//
// Usage: node main.ts  (reads MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR,
// defaults /input and /output like the harness).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Clue = number[];

interface Puzzle {
  width: number;
  height: number;
  rows: Clue[];
  cols: Clue[];
}

export function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string): Clue =>
    l.trim() === '0' || l.trim() === '' ? [] : l.trim().split(/\s+/).map(Number);
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

// ---------------------------------------------------------------------------
// Exact line solver (own implementation of the standard forward/backward DP).
//
// For a line of length L with clue blocks b[0..k-1]:
//   fwd[j][i] = blocks 0..j-1 can be placed inside cells [0, i)
//   bwd[j][i] = blocks j..k-1 can be placed inside cells [i, L)
// A cell is forced filled iff every consistent placement fills it, forced
// empty iff every consistent placement leaves it empty.
// Returns: -1 contradiction, otherwise the number of newly forced cells,
// writing forced values into `forced` (0 = not forced, else FILLED/EMPTY).
// `work` counts line solves for deterministic budgeting.
export function solveLine(
  line: Int8Array,
  clue: Clue,
  forced: Int8Array,
  scratch: {
    fwd: Uint8Array;
    bwd: Uint8Array;
    preF: Int32Array;
    preE: Int32Array;
    fillMark: Int32Array;
  },
): number {
  const L = line.length;
  const k = clue.length;
  const { fwd, bwd, preF, preE } = scratch;
  // Prefix counts of filled / empty cells.
  preF[0] = 0;
  preE[0] = 0;
  for (let i = 0; i < L; i++) {
    preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
    preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noFilled = (a: number, b: number): boolean => preF[b] - preF[a] === 0;
  const noEmpty = (a: number, b: number): boolean => preE[b] - preE[a] === 0;

  const W1 = L + 1;
  // fwd[j * W1 + i]
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    const prev = (j - 1) * W1;
    fwd[base] = 0;
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
        }
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return -1;

  const W2 = L + 2;
  // bwd[j * W2 + i], j in 0..k, i in 0..L
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W2;
    const next = (j + 1) * W2;
    bwd[base + L] = 0;
    bwd[base + L + 1] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
        }
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }

  // Forced cells. canFill[c] (some consistent placement fills c) is
  // computed for all cells at once: every valid block start (j, s) adds
  // +1 over its span in a difference array, one sweep recovers coverage.
  // canEmpty[c]: some j with fwd[j][c] and bwd[j][c+1].
  const { fillMark } = scratch;
  fillMark.fill(0);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let st = 0; st + len <= L; st++) {
      if (!noEmpty(st, st + len)) continue;
      const left =
        j === 0 ? fwd[st] === 1 : st >= 1 && line[st - 1] !== FILLED && fwd[j * W1 + st - 1] === 1;
      if (!left) continue;
      const e = st + len;
      const right =
        j === k - 1
          ? bwd[k * W2 + e] === 1
          : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[st]++;
      fillMark[e]--;
    }
  }
  let nForced = 0;
  forced.fill(0);
  let cover = 0;
  for (let c = 0; c < L; c++) {
    cover += fillMark[c]!;
    if (line[c] !== UNKNOWN) continue;
    let canEmpty = false;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty = true;
        break;
      }
    }
    const canFill = cover > 0;
    if (!canEmpty && !canFill) return -1;
    if (canFill && !canEmpty) {
      forced[c] = FILLED;
      nForced++;
    } else if (canEmpty && !canFill) {
      forced[c] = EMPTY;
      nForced++;
    }
  }
  return nForced;
}

// ---------------------------------------------------------------------------
// Solver state for one puzzle.
export class Solver {
  p: Puzzle;
  W: number;
  H: number;
  grid: Int8Array;
  unknowns: number; // unknown cells remaining (maintained incrementally)
  work: number = 0; // line solves performed (deterministic budget unit)
  nodes: number = 0; // DFS nodes visited
  lineBuf: Int8Array;
  forcedBuf: Int8Array;
  scratch: { fwd: Uint8Array; bwd: Uint8Array; preF: Int32Array; preE: Int32Array };
  // v3: placement-count cache (per puzzle; a new Solver is built per
  // puzzle, so it is naturally cleared between puzzles). Key: clue +
  // line contents. Counts are capped exact integers (Float64 exact to
  // 2^53, cap 1e12), so every lookup is deterministic.
  pcCache: Map<string, number>;
  pcFwd: Float64Array;
  pcPreF: Int32Array;
  pcPreE: Int32Array;
  // v3: line-solve cache: (clue + line contents) -> forced cells (or -1
  // for contradiction). solveLine is a pure function of (line, clue),
  // so a cached result is identical to a fresh solve. Capped at 20000
  // entries (insertion stops, lookups continue) to bound memory.
  slCache: Map<string, { n: number; forced: Int8Array } | -1>;
  slHits: number = 0;
  slMiss: number = 0;

  constructor(p: Puzzle) {
    this.p = p;
    this.W = p.width;
    this.H = p.height;
    this.grid = new Int8Array(this.W * this.H);
    this.unknowns = this.W * this.H;
    const maxL = Math.max(this.W, this.H);
    const maxK = Math.max(
      ...p.rows.map((c) => c.length),
      ...p.cols.map((c) => c.length),
    );
    this.lineBuf = new Int8Array(maxL);
    this.forcedBuf = new Int8Array(maxL);
    this.scratch = {
      fwd: new Uint8Array((maxK + 1) * (maxL + 1)),
      bwd: new Uint8Array((maxK + 1) * (maxL + 2)),
      preF: new Int32Array(maxL + 1),
      preE: new Int32Array(maxL + 1),
      fillMark: new Int32Array(maxL + 1),
    };
    this.pcCache = new Map<string, number>();
    this.pcFwd = new Float64Array((maxK + 1) * (maxL + 1));
    this.pcPreF = new Int32Array(maxL + 1);
    this.pcPreE = new Int32Array(maxL + 1);
    this.slCache = new Map<string, { n: number; forced: Int8Array } | -1>();
  }

  // v3: number of consistent placements of a line (capped at 1e12), from
  // the same forward DP as solveLine but counting instead of deciding.
  // Only the forward table is needed: total = fwd[k][L]. Returns 0 when
  // the line is contradictory. `work` is NOT charged here: counting is a
  // branch-ordering aid, and charging it would make the budget depend on
  // how often the cache misses; the deterministic unit stays line solves.
  countPlacements(line: Int8Array, clue: Clue): number {
    const L = line.length;
    const k = clue.length;
    const fwd = this.pcFwd;
    const preF = this.pcPreF;
    const preE = this.pcPreE;
    const CAP = 1e12;
    preF[0] = 0;
    preE[0] = 0;
    for (let i = 0; i < L; i++) {
      preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
      preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
    }
    const noFilled = (a: number, b: number): boolean => preF[b]! - preF[a]! === 0;
    const noEmpty = (a: number, b: number): boolean => preE[b]! - preE[a]! === 0;
    const W1 = L + 1;
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      fwd[base] = 0;
      for (let i = 1; i <= L; i++) {
        let v = line[i - 1] !== FILLED ? fwd[base + i - 1]! : 0;
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) v += fwd[s]!;
          else if (s >= 1 && line[s - 1] !== FILLED) v += fwd[prev + s - 1]!;
        }
        fwd[base + i] = v > CAP ? CAP : v;
      }
    }
    return fwd[k * W1 + L]!;
  }

  // v3: cached placement count for one line. Key is deterministic
  // (clue + exact line contents); a cache hit returns the same number
  // a fresh count would, so determinism is unaffected.
  linePlacements(isRow: boolean, idx: number): number {
    const line = this.readLine(isRow, idx);
    const clue = isRow ? this.p.rows[idx]! : this.p.cols[idx]!;
    let key = clue.join(',') + '|';
    for (let i = 0; i < line.length; i++) key += line[i];
    const hit = this.pcCache.get(key);
    if (hit !== undefined) return hit;
    const n = this.countPlacements(line, clue);
    this.pcCache.set(key, n);
    return n;
  }

  // v3: cached line solve. solveLine is a pure function of (line, clue),
  // so a hit returns exactly what a fresh solve would. The forced array
  // is copied out because forcedBuf is shared scratch.
  solveLineCached(line: Int8Array, clue: Clue): number {
    let key = clue.join(',') + '|';
    for (let i = 0; i < line.length; i++) key += line[i];
    const hit = this.slCache.get(key);
    if (hit !== undefined) {
      this.slHits++;
      if (hit === -1) return -1;
      this.forcedBuf.set(hit.forced);
      return hit.n;
    }
    this.slMiss++;
    const n = solveLine(line, clue, this.forcedBuf, this.scratch);
    if (this.slCache.size < 20000) {
      if (n < 0) this.slCache.set(key, -1);
      else this.slCache.set(key, { n, forced: this.forcedBuf.slice(0, line.length) });
    }
    return n;
  }

  // Copy the grid out for trial branches (unknowns count travels along).
  snapshot(): { g: Int8Array; u: number } {
    return { g: this.grid.slice(), u: this.unknowns };
  }
  restore(snap: { g: Int8Array; u: number }): void {
    this.grid.set(snap.g);
    this.unknowns = snap.u;
  }

  unknownCount(): number {
    return this.unknowns;
  }

  // Read one line (row y or column x) into lineBuf.
  readLine(isRow: boolean, idx: number): Int8Array {
    if (isRow) {
      const off = idx * this.W;
      for (let i = 0; i < this.W; i++) this.lineBuf[i] = this.grid[off + i]!;
      return this.lineBuf.subarray(0, this.W);
    }
    for (let i = 0; i < this.H; i++) this.lineBuf[i] = this.grid[i * this.W + idx]!;
    return this.lineBuf.subarray(0, this.H);
  }

  writeLine(isRow: boolean, idx: number, forced: Int8Array): void {
    // Forced cells are always UNKNOWN before (the line solver only forces
    // unknown cells), so each one drops the unknown count by one.
    if (isRow) {
      const off = idx * this.W;
      for (let i = 0; i < this.W; i++) {
        if (forced[i] !== 0) {
          this.grid[off + i] = forced[i]!;
          this.unknowns--;
        }
      }
    } else {
      for (let i = 0; i < this.H; i++) {
        if (forced[i] !== 0) {
          this.grid[i * this.W + idx] = forced[i]!;
          this.unknowns--;
        }
      }
    }
  }

  // Propagate to a fixed point. Returns 'solved' | 'stuck' | 'contradiction'.
  // Incremental: only lines seeded (or touched by a forced cell) are
  // re-solved. Pass null seeds to (re-)solve every line (initial call).
  // A trial that sets one cell seeds just that cell's row and column, so a
  // trial costs a handful of line solves instead of a full grid sweep.
  propagate(seedRows: number[] | null = null, seedCols: number[] | null = null): string {
    const rowDirty = new Uint8Array(this.H);
    const colDirty = new Uint8Array(this.W);
    const rowQ: number[] = [];
    const colQ: number[] = [];
    const markRow = (y: number): void => {
      if (!rowDirty[y]) {
        rowDirty[y] = 1;
        rowQ.push(y);
      }
    };
    const markCol = (x: number): void => {
      if (!colDirty[x]) {
        colDirty[x] = 1;
        colQ.push(x);
      }
    };
    if (seedRows === null) for (let y = 0; y < this.H; y++) markRow(y);
    else for (const y of seedRows) markRow(y);
    if (seedCols === null) for (let x = 0; x < this.W; x++) markCol(x);
    else for (const x of seedCols) markCol(x);
    while (rowQ.length > 0 || colQ.length > 0) {
      while (rowQ.length > 0) {
        const y = rowQ.pop()!;
        rowDirty[y] = 0;
        const line = this.readLine(true, y);
        this.work++;
        const n = this.solveLineCached(line, this.p.rows[y]!);
        if (n < 0) return 'contradiction';
        if (n > 0) {
          for (let x = 0; x < this.W; x++) {
            if (this.forcedBuf[x] !== 0) markCol(x);
          }
          this.writeLine(true, y, this.forcedBuf);
        }
      }
      while (colQ.length > 0) {
        const x = colQ.pop()!;
        colDirty[x] = 0;
        const line = this.readLine(false, x);
        this.work++;
        const n = this.solveLineCached(line, this.p.cols[x]!);
        if (n < 0) return 'contradiction';
        if (n > 0) {
          for (let y = 0; y < this.H; y++) {
            if (this.forcedBuf[y] !== 0) markRow(y);
          }
          this.writeLine(false, x, this.forcedBuf);
        }
      }
    }
    return this.unknownCount() === 0 ? 'solved' : 'stuck';
  }

  // Count unknown cells on one line.
  lineUnknown(isRow: boolean, idx: number): number {
    let n = 0;
    if (isRow) {
      const off = idx * this.W;
      for (let x = 0; x < this.W; x++) if (this.grid[off + x] === UNKNOWN) n++;
    } else {
      for (let y = 0; y < this.H; y++) if (this.grid[y * this.W + idx] === UNKNOWN) n++;
    }
    return n;
  }

  // Full-sweep probing: probe every unknown
  // cell, line by line from most to least constrained, applying every
  // deduction found; repeat passes until a full pass finds nothing.
  probeAll(trialBudget: number): string {
    let trials = 0;
    let totalDeduced = 0;
    for (;;) {
      let deducedThisPass = 0;
      // Lines ordered by unknown count ascending, rows before columns.
      const order: { isRow: boolean; idx: number; unk: number }[] = [];
      for (let y = 0; y < this.H; y++) {
        const u = this.lineUnknown(true, y);
        if (u > 0) order.push({ isRow: true, idx: y, unk: u });
      }
      for (let x = 0; x < this.W; x++) {
        const u = this.lineUnknown(false, x);
        if (u > 0) order.push({ isRow: false, idx: x, unk: u });
      }
      order.sort((a, b) => a.unk - b.unk || (a.isRow === b.isRow ? a.idx - b.idx : a.isRow ? -1 : 1));
      for (const o of order) {
        if (trials >= trialBudget) return 'stuck';
        const len = o.isRow ? this.W : this.H;
        const line = this.readLine(o.isRow, o.idx);
        const cells: number[] = [];
        for (let c = 0; c < len; c++) if (line[c] === UNKNOWN) cells.push(c);
        for (const c of cells) {
          if (trials >= trialBudget) return 'stuck';
          // Cell may have been settled by an earlier deduction this pass.
          if (this.getCell(o.isRow, o.idx, c) !== UNKNOWN) continue;
          for (const v of [FILLED, EMPTY]) {
            if (trials >= trialBudget) return 'stuck';
            const snap = this.snapshot();
            this.setCell(o.isRow, o.idx, c, v);
            trials++;
            const r = this.propagate(
              [o.isRow ? o.idx : c],
              [o.isRow ? c : o.idx],
            );
            if (r === 'contradiction') {
              this.restore(snap);
              this.setCell(o.isRow, o.idx, c, v === FILLED ? EMPTY : FILLED);
              const r2 = this.propagate(
                [o.isRow ? o.idx : c],
                [o.isRow ? c : o.idx],
              );
              if (r2 === 'contradiction') return 'contradiction';
              if (r2 === 'solved') return 'solved';
              deducedThisPass++;
              totalDeduced++;
              break;
            }
            if (r === 'solved') return 'solved';
            this.restore(snap);
          }
        }
      }
      if (deducedThisPass === 0) break;
    }
    void totalDeduced;
    return this.unknownCount() === 0 ? 'solved' : 'stuck';
  }

  getCell(isRow: boolean, idx: number, c: number): number {
    return isRow ? this.grid[idx * this.W + c]! : this.grid[c * this.W + idx]!;
  }

  setCell(isRow: boolean, idx: number, c: number, v: number): void {
    const i = isRow ? idx * this.W + c : c * this.W + idx;
    if (this.grid[i] === UNKNOWN) this.unknowns--;
    this.grid[i] = v;
  }

  // Set one cell by flat index (branching); same unknowns bookkeeping.
  setFlat(i: number, v: number): void {
    if (this.grid[i] === UNKNOWN) this.unknowns--;
    this.grid[i] = v;
  }

  // Lookahead branching (the strong move for large puzzles): for a small
  // set of candidate cells on the most constrained lines, trial both
  // values with seeded propagation and count how many cells each trial
  // settles. A trial that contradicts forces the other value (a probing
  // deduction, applied at once). Otherwise branch on the cell whose worse
  // side settles the most — the most constraining cell — trying the side
  // that settles more first. Returns 'solved' | 'contradiction' |
  // 'deduced' (a value was forced; caller re-runs lookahead) or a branch.
  lookahead(
    maxCells: number,
  ):
    | { kind: 'solved' }
    | { kind: 'contradiction' }
    | { kind: 'deduced' }
    | { kind: 'branch'; y: number; x: number; first: number } {
    // Candidate cells: unknown cells of the most constrained lines first.
    const order: { isRow: boolean; idx: number; unk: number }[] = [];
    for (let y = 0; y < this.H; y++) {
      const u = this.lineUnknown(true, y);
      if (u > 0) order.push({ isRow: true, idx: y, unk: u });
    }
    for (let x = 0; x < this.W; x++) {
      const u = this.lineUnknown(false, x);
      if (u > 0) order.push({ isRow: false, idx: x, unk: u });
    }
    order.sort((a, b) => a.unk - b.unk || (a.isRow === b.isRow ? a.idx - b.idx : a.isRow ? -1 : 1));
    // v3: branch on the line with the fewest consistent placements, not
    // the fewest unknowns. Placement counts are computed (cached) for
    // the 6 most constrained lines only, to bound the cost; those lines
    // are then re-ordered by placement count (ties: fewer unknowns,
    // rows before columns, lower index — all deterministic).
    const head = order.slice(0, 6);
    const withPc: { isRow: boolean; idx: number; unk: number; pc: number }[] = [];
    for (const o of head) {
      const pc = this.linePlacements(o.isRow, o.idx);
      if (pc <= 0) return { kind: 'contradiction' };
      withPc.push({ isRow: o.isRow, idx: o.idx, unk: o.unk, pc });
    }
    withPc.sort(
      (a, b) =>
        a.pc - b.pc ||
        a.unk - b.unk ||
        (a.isRow === b.isRow ? a.idx - b.idx : a.isRow ? -1 : 1),
    );
    const orderedLines = [...withPc, ...order.slice(6)];
    const cands: { y: number; x: number }[] = [];
    for (const o of orderedLines) {
      if (cands.length >= maxCells) break;
      const len = o.isRow ? this.W : this.H;
      const line = this.readLine(o.isRow, o.idx);
      for (let c = 0; c < len && cands.length < maxCells; c++) {
        if (line[c] === UNKNOWN) {
          cands.push(o.isRow ? { y: o.idx, x: c } : { y: c, x: o.idx });
        }
      }
    }
    if (cands.length === 0) return { kind: 'solved' };
    const before = this.unknowns;
    let best: { y: number; x: number; first: number; worst: number; bestSide: number } | null = null;
    for (const cand of cands) {
      const settled: number[] = [];
      for (const v of [FILLED, EMPTY]) {
        const snap = this.snapshot();
        this.setFlat(cand.y * this.W + cand.x, v);
        const r = this.propagate([cand.y], [cand.x]);
        if (r === 'contradiction') {
          this.restore(snap);
          this.setFlat(cand.y * this.W + cand.x, v === FILLED ? EMPTY : FILLED);
          const r2 = this.propagate([cand.y], [cand.x]);
          if (r2 === 'contradiction') return { kind: 'contradiction' };
          if (r2 === 'solved') return { kind: 'solved' };
          return { kind: 'deduced' };
        }
        if (r === 'solved') return { kind: 'solved' };
        settled.push(before - this.unknowns);
        this.restore(snap);
      }
      const worst = Math.min(settled[0]!, settled[1]!);
      const bestSide = Math.max(settled[0]!, settled[1]!);
      const first = settled[0]! >= settled[1]! ? FILLED : EMPTY;
      if (
        best === null ||
        worst > best.worst ||
        (worst === best.worst && bestSide > best.bestSide) ||
        (worst === best.worst && bestSide === best.bestSide && (cand.y < best.y || (cand.y === best.y && cand.x < best.x)))
      ) {
        best = { y: cand.y, x: cand.x, first, worst, bestSide };
      }
    }
    if (best === null) return { kind: 'solved' };
    return { kind: 'branch', y: best.y, x: best.x, first: best.first };
  }

  // Depth-first search. Returns 'solved' | 'stuck' (budget exhausted).
  // nodeBudget caps DFS nodes, workBudget caps line solves; both are
  // deterministic work counts, never wall-clock time. Seeds name the lines
  // changed by the branch that led here (null = all).
  search(
    nodeBudget: number,
    workBudget: number,
    probeTrials: number,
    depth: number,
    seedRows: number[] | null = null,
    seedCols: number[] | null = null,
  ): string {
    this.nodes++;
    if (this.nodes > nodeBudget || this.work > workBudget) return 'stuck';
    const r = this.propagate(seedRows, seedCols);
    if (r === 'solved') return 'solved';
    if (r === 'contradiction') return 'contradiction';
    // Full probing sweep at the root only: it cracks medium puzzles open.
    if (depth === 0 && probeTrials > 0) {
      const pr = this.probeAll(probeTrials);
      if (pr === 'solved') return 'solved';
      if (pr === 'contradiction') return 'contradiction';
      if (this.work > workBudget) return 'stuck';
    }
    // Lookahead loop: apply every forced deduction, then branch on the
    // most constraining cell.
    for (;;) {
      if (this.work > workBudget) return 'stuck';
      const la = this.lookahead(depth <= 2 ? 16 : 8);
      if (la.kind === 'solved') return 'solved';
      if (la.kind === 'contradiction') return 'contradiction';
      if (la.kind === 'deduced') continue;
      const second = la.first === FILLED ? EMPTY : FILLED;
      for (const v of [la.first, second]) {
        const snap = this.snapshot();
        this.setFlat(la.y * this.W + la.x, v);
        const rr = this.search(nodeBudget, workBudget, probeTrials, depth + 1, [la.y], [la.x]);
        if (rr === 'solved') return 'solved';
        this.restore(snap);
        if (this.nodes > nodeBudget || this.work > workBudget) return 'stuck';
      }
      return 'stuck';
    }
  }

  // Solve one puzzle. Budgets are deterministic work counts.
  solve(nodeBudget: number, workBudget: number, probeTrials: number): boolean {
    const r = this.search(nodeBudget, workBudget, probeTrials, 0);
    return r === 'solved';
  }

  toText(): string {
    const out: string[] = [];
    for (let y = 0; y < this.H; y++) {
      let s = '';
      for (let x = 0; x < this.W; x++) s += this.grid[y * this.W + x] === FILLED ? '#' : '.';
      out.push(s);
    }
    return out.join('\n') + '\n';
  }
}

// Per-puzzle budgets by size (deterministic work counts: DFS nodes, line
// solves, probe trials). Chosen so the whole set stays well inside the
// 60 s wall on this VM with margin for a slower server. v3 rebalance:
// probing burns most of the large-puzzle budget for ~1 cell (measured:
// probeAll(6000) costs ~15k of 22k work on 60-70 puzzles), so large
// puzzles get fewer probes and the work goes to DFS instead; medium
// puzzles get more work because i005 already uses ~88k of 90k.
function budgets(p: Puzzle): { nodes: number; work: number; probes: number } {
  const area = p.width * p.height;
  if (area <= 1000) return { nodes: 4000, work: 60000, probes: 4000 };
  if (area <= 2500) return { nodes: 12000, work: 150000, probes: 20000 };
  return { nodes: 20000, work: 60000, probes: 2000 };
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir).sort();
  for (const id of ids) {
    const text = readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8');
    const p = parsePuzzle(text);
    const s = new Solver(p);
    const b = budgets(p);
    const solved = s.solve(b.nodes, b.work, b.probes);
    if (!solved) {
      // Partial grid is still a valid-format answer (0 points for this
      // instance) — never leave a puzzle unanswered and never spin past
      // the wall clock: budgets above are pure work counts.
    }
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), s.toText());
  }
}

const isMain =
  process.argv[1] != null &&
  (process.argv[1].endsWith('/main.ts') || process.argv[1].endsWith('\\main.ts'));
if (isMain) main();
