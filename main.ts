// Nonogram solver.
//
// Strategy: exact line propagation, strengthened by probing, plus a
// probing-guided search.
//   * For one line, an automaton DP over the clue blocks computes, for
//     every cell, whether some valid completion of the line fills it and
//     whether some valid completion leaves it empty. A cell that only
//     completes one way is forced. Lines are re-analysed whenever a
//     perpendicular line changes a cell, until a fixed point.
//   * The drawn puzzles are random and dense, and line propagation alone
//     can leave almost every cell open, so the solver probes: a cell is
//     tentatively set to one value and the grid is propagated. If that
//     contradicts, the other value is forced. If both values survive, any
//     cell the two trials agree on is forced too (it holds in every
//     solution). Probing repeats until it stalls.
//   * If unknowns remain after probing, the search branches on the cell
//     whose probes changed the most cells, and recurses.
//   * All budgets are counted in line analyses, never in wall time, so
//     two runs of the program always write identical bytes. On budget
//     exhaustion the best partial grid is still written in valid format.
//
// Input:  /input/<id>/puzzle.txt  ("<width> <height>", then the row clues,
//         one line each, then the column clues; a clue of "0" is empty).
// Output: /output/<id>/solution.txt, one line per row of '#' and '.'.

import { readFileSync, writeFileSync, mkdirSync, readdirSync } from 'node:fs';

const UNKNOWN = -1, EMPTY = 0, FILLED = 1;

// ---------------------------------------------------------------------------
// The clue automaton of one line. States:
//   gap state j (0..k): blocks before j are placed, the previous cell is
//     empty (or the line has not started); the next block to place is j.
//   block state (j, r), 1 <= r <= b[j]: r cells of block j are placed.
// go0[s] / go1[s] give the state after consuming an empty / filled cell,
// or -1 when the state cannot consume that value.
// ---------------------------------------------------------------------------
function buildAutomaton(clue) {
  const k = clue.length;
  const off = new Int32Array(k + 1);
  for (let j = 0; j < k; j++) off[j + 1] = off[j] + clue[j];
  const states = k + 1 + off[k];
  const go0 = new Int32Array(states).fill(-1);
  const go1 = new Int32Array(states).fill(-1);
  for (let j = 0; j <= k; j++) {
    go0[j] = j; // a gap absorbs empty cells
    if (j < k) go1[j] = k + 1 + off[j]; // start block j (r = 1)
  }
  for (let j = 0; j < k; j++) {
    for (let r = 1; r <= clue[j]; r++) {
      const s = k + 1 + off[j] + r - 1;
      if (r < clue[j]) go1[s] = s + 1; // extend the block
      else go0[s] = j + 1; // block complete: an empty cell moves to gap j+1
    }
  }
  // Accepting states at the end of the line: the trailing gap, or the
  // just-completed last block.
  const accept = new Uint8Array(states);
  accept[k] = 1;
  if (k > 0) accept[k + 1 + off[k] - 1] = 1;
  return { go0, go1, states, accept };
}

// ---------------------------------------------------------------------------
// Line analysis for propagation, using flat scratch buffers (P.f / P.b,
// row stride P.stride) so the search never allocates per line. Returns
// null when the line has no completion, otherwise fills `must` with the
// only possible value of each cell, or UNKNOWN where both values complete.
// ---------------------------------------------------------------------------
function analyseLine(cells, aut, must, P) {
  const n = cells.length;
  const { go0, go1, states, accept } = aut;
  const st = P.stride, B = P.b, F = P.f;
  P.work++;
  workUsed++;
  // Backward reachable sets: B[i * st + s] = state s can still consume
  // cells i..n-1 into an accepting state.
  for (let s = 0; s < states; s++) B[n * st + s] = accept[s];
  for (let i = n - 1; i >= 0; i--) {
    const v = cells[i], cur = i * st, nxt = (i + 1) * st;
    for (let s = 0; s < states; s++) {
      B[cur + s] = (v !== FILLED && go0[s] >= 0 && B[nxt + go0[s]]) ||
        (v !== EMPTY && go1[s] >= 0 && B[nxt + go1[s]]) ? 1 : 0;
    }
  }
  if (!B[0]) return null; // state 0 cannot complete the line
  // Forward reachable set in F[0..states), advanced cell by cell.
  for (let s = 0; s < states; s++) F[s] = s === 0 ? 1 : 0;
  for (let i = 0; i < n; i++) {
    const v = cells[i], nxt = (i + 1) * st;
    let canFill = false, canEmpty = false;
    for (let s = 0; s < states; s++) {
      if (!F[s]) continue;
      if (!canEmpty && go0[s] >= 0 && B[nxt + go0[s]]) canEmpty = true;
      if (!canFill && go1[s] >= 0 && B[nxt + go1[s]]) canFill = true;
      if (canFill && canEmpty) break;
    }
    if (!canFill && !canEmpty) return null;
    if (v === FILLED && !canFill) return null;
    if (v === EMPTY && !canEmpty) return null;
    must[i] = v !== UNKNOWN ? v
      : canFill && canEmpty ? UNKNOWN
      : canFill ? FILLED : EMPTY;
    // Advance the forward set into F[states..2*states) and swap halves.
    for (let s = 0; s < states; s++) F[states + s] = 0;
    for (let s = 0; s < states; s++) {
      if (!F[s]) continue;
      if (v !== FILLED && go0[s] >= 0) F[states + go0[s]] = 1;
      if (v !== EMPTY && go1[s] >= 0) F[states + go1[s]] = 1;
    }
    F.copyWithin(0, states, 2 * states);
  }
  return must;
}

// ---------------------------------------------------------------------------
// Propagation over the whole grid. `dirty` holds line keys to (re)analyse:
// a row r is key r, a column c is key H + c. Returns the number of cells
// newly set, or -1 on contradiction.
// ---------------------------------------------------------------------------
function propagate(grid, P, dirty) {
  const { W, H, rowAuts, colAuts } = P;
  const inQueue = new Uint8Array(H + W);
  const queue = [];
  for (const key of dirty) {
    if (!inQueue[key]) { inQueue[key] = 1; queue.push(key); }
  }
  const line = P.line, must = P.must;
  let set = 0;
  while (queue.length > 0) {
    const key = queue.pop();
    inQueue[key] = 0;
    const isRow = key < H;
    const idx = isRow ? key : key - H;
    const aut = isRow ? rowAuts[idx] : colAuts[idx];
    const len = isRow ? W : H;
    for (let i = 0; i < len; i++) line[i] = isRow ? grid[idx * W + i] : grid[i * W + idx];
    if (analyseLine(line.subarray(0, len), aut, must.subarray(0, len), P) === null) return -1;
    for (let i = 0; i < len; i++) {
      if (must[i] === UNKNOWN) continue;
      const pos = isRow ? idx * W + i : i * W + idx;
      if (grid[pos] === UNKNOWN) {
        grid[pos] = must[i];
        set++;
        const cross = isRow ? H + i : i;
        if (!inQueue[cross]) { inQueue[cross] = 1; queue.push(cross); }
      } else if (grid[pos] !== must[i]) {
        return -1; // cannot happen: the DP respects known cells
      }
    }
  }
  return set;
}

function allLineKeys(P) {
  const keys = [];
  for (let r = 0; r < P.H; r++) keys.push(r);
  for (let c = 0; c < P.W; c++) keys.push(P.H + c);
  return keys;
}

// ---------------------------------------------------------------------------
// Probing solver. One round: propagate, then probe every unknown cell.
// A probe that contradicts forces the opposite value; a cell whose two
// probes agree on other cells forces those cells (consensus). Rounds
// repeat while they make progress; then the search branches on the cell
// whose probes set the most cells, and recurses.
// ---------------------------------------------------------------------------
// Work is counted in line analyses, shared across the whole set, and
// capped two ways: a per-instance cap so one hard puzzle cannot starve
// the rest, and a total cap sized to keep the whole run far inside its
// wall budget on any comparable machine. Both caps are pure functions of
// the input, so the run stays deterministic.
let workUsed = 0;
const INSTANCE_WORK_CAP = 220_000;
const TOTAL_WORK_CAP = 500_000;

function solveByProbing(grid, P, depth) {
  const { W, H } = P;
  const total = W * H;
  const gainF = new Int32Array(total), gainE = new Int32Array(total);
  for (;;) {
    if (propagate(grid, P, allLineKeys(P)) < 0) return false;
    if (!grid.includes(UNKNOWN)) return true;
    gainF.fill(0);
    gainE.fill(0);
    let progressed = false;
    for (let pos = 0; pos < total; pos++) {
      if (grid[pos] !== UNKNOWN) continue;
      if (workUsed > P.deadline) return false;
      const row = (pos / W) | 0, col = pos % W;
      const trials = [];
      let forcedVal = UNKNOWN;
      for (const v of [FILLED, EMPTY]) {
        const t = Int8Array.from(grid);
        t[pos] = v;
        const cnt = propagate(t, P, [row, H + col]);
        if (cnt < 0) { forcedVal = 1 - v; break; }
        trials.push(t);
        if (v === FILLED) gainF[pos] = cnt; else gainE[pos] = cnt;
      }
      if (forcedVal !== UNKNOWN) {
        grid[pos] = forcedVal;
        if (propagate(grid, P, [row, H + col]) < 0) return false;
        progressed = true;
        if (!grid.includes(UNKNOWN)) return true;
        continue;
      }
      // Consensus: cells both trials set to the same value hold in every
      // solution, so they can be fixed in the real grid.
      const [t0, t1] = trials;
      const seeds = new Set();
      let any = false;
      for (let i = 0; i < total; i++) {
        if (grid[i] === UNKNOWN && t0[i] !== UNKNOWN && t0[i] === t1[i]) {
          grid[i] = t0[i];
          seeds.add((i / W) | 0);
          seeds.add(H + (i % W));
          any = true;
        }
      }
      if (any) {
        if (propagate(grid, P, [...seeds]) < 0) return false;
        progressed = true;
        if (!grid.includes(UNKNOWN)) return true;
      }
    }
    if (progressed) continue;
    // No probe forced anything: branch on the most informative cell.
    if (depth >= 200) return false;
    let branchPos = -1, branchGain = -1;
    for (let pos = 0; pos < total; pos++) {
      if (grid[pos] !== UNKNOWN) continue;
      const g = gainF[pos] + gainE[pos];
      if (g > branchGain) { branchGain = g; branchPos = pos; }
    }
    if (branchPos === -1) return false;
    const order = gainF[branchPos] >= gainE[branchPos] ? [FILLED, EMPTY] : [EMPTY, FILLED];
    for (const v of order) {
      const child = Int8Array.from(grid);
      child[branchPos] = v;
      if (solveByProbing(child, P, depth + 1)) {
        grid.set(child);
        return true;
      }
      if (workUsed > P.deadline) return false;
    }
    return false;
  }
}

// ---------------------------------------------------------------------------
// One puzzle.
// ---------------------------------------------------------------------------
function solvePuzzle(W, H, rowClues, colClues) {
  const rowAuts = rowClues.map(buildAutomaton);
  const colAuts = colClues.map(buildAutomaton);
  let maxStates = 0;
  for (const a of [...rowAuts, ...colAuts]) maxStates = Math.max(maxStates, a.states);
  const maxLen = Math.max(W, H);
  const P = {
    W, H, rowAuts, colAuts,
    line: new Int8Array(maxLen),
    must: new Int8Array(maxLen),
    stride: maxStates,
    f: new Uint8Array(2 * maxStates),
    b: new Uint8Array((maxLen + 1) * maxStates),
    work: 0,
    deadline: Math.min(workUsed + INSTANCE_WORK_CAP, TOTAL_WORK_CAP),
  };
  const grid = new Int8Array(W * H).fill(UNKNOWN);
  solveByProbing(grid, P, 0);
  return grid;
}

// ---------------------------------------------------------------------------
// Driver.
// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (s) => {
    const t = s.trim();
    return t === '0' || t === '' ? [] : t.split(/\s+/).map(Number);
  };
  const rowClues = [], colClues = [];
  for (let r = 0; r < H; r++) rowClues.push(clue(lines[1 + r]));
  for (let c = 0; c < W; c++) colClues.push(clue(lines[1 + H + c]));
  return { W, H, rowClues, colClues };
}

function main() {
  const ids = readdirSync('/input', { withFileTypes: true })
    .filter((d) => d.isDirectory())
    .map((d) => d.name)
    .sort();
  for (const id of ids) {
    const text = readFileSync(`/input/${id}/puzzle.txt`, 'utf8');
    const { W, H, rowClues, colClues } = parsePuzzle(text);
    const grid = solvePuzzle(W, H, rowClues, colClues);
    let out = '';
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) out += grid[r * W + c] === FILLED ? '#' : '.';
      out += '\n';
    }
    mkdirSync(`/output/${id}`, { recursive: true });
    writeFileSync(`/output/${id}/solution.txt`, out);
  }
}

main();
