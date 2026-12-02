import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// Nonogram solver: exact line GAC (bitset DP) + belief propagation + repair/local search
// + BP-guided decimation with CBJ + CDCL conflict learning with probing. Deterministic:
// all budgets are work counters, all randomness is seeded.


const UNK = 0, FIL = 1, EMP = 2;
const CAP = 1e15;
const NEG = -1e100;

// 3-word bitset helpers (module-level for inlining)
function bsShl(B, d, s, sh) {
  const ws = sh >> 5, bs = sh & 31;
  const s0 = B[s], s1 = B[s + 1], s2 = B[s + 2];
  if (ws === 0) {
    B[d] = s0 << bs;
    B[d + 1] = (s1 << bs) | (bs ? s0 >>> (32 - bs) : 0);
    B[d + 2] = (s2 << bs) | (bs ? s1 >>> (32 - bs) : 0);
  } else if (ws === 1) {
    B[d] = 0;
    B[d + 1] = s0 << bs;
    B[d + 2] = (s1 << bs) | (bs ? s0 >>> (32 - bs) : 0);
  } else if (ws === 2) {
    B[d] = 0; B[d + 1] = 0; B[d + 2] = s0 << bs;
  } else { B[d] = 0; B[d + 1] = 0; B[d + 2] = 0; }
}
function bsShr(B, d, s, sh) {
  const ws = sh >> 5, bs = sh & 31;
  const s0 = B[s], s1 = B[s + 1], s2 = B[s + 2];
  if (ws === 0) {
    B[d] = (s0 >>> bs) | (bs ? s1 << (32 - bs) : 0);
    B[d + 1] = (s1 >>> bs) | (bs ? s2 << (32 - bs) : 0);
    B[d + 2] = s2 >>> bs;
  } else if (ws === 1) {
    B[d] = (s1 >>> bs) | (bs ? s2 << (32 - bs) : 0);
    B[d + 1] = s2 >>> bs;
    B[d + 2] = 0;
  } else if (ws === 2) {
    B[d] = s2 >>> bs; B[d + 1] = 0; B[d + 2] = 0;
  } else { B[d] = 0; B[d + 1] = 0; B[d + 2] = 0; }
}
function bsClosure(B, X, ES, T1) {
  let x0 = B[X], x1 = B[X + 1], x2 = B[X + 2];
  // shift 1
  x0 |= (x0 << 1) & B[ES];
  x1 |= ((x1 << 1) | (x0 >>> 31)) & B[ES + 1];
  x2 |= ((x2 << 1) | (x1 >>> 31)) & B[ES + 2];
  // shift 2
  x0 |= (x0 << 2) & B[ES + 3];
  x1 |= ((x1 << 2) | (x0 >>> 30)) & B[ES + 4];
  x2 |= ((x2 << 2) | (x1 >>> 30)) & B[ES + 5];
  // shift 4
  x0 |= (x0 << 4) & B[ES + 6];
  x1 |= ((x1 << 4) | (x0 >>> 28)) & B[ES + 7];
  x2 |= ((x2 << 4) | (x1 >>> 28)) & B[ES + 8];
  // shift 8
  x0 |= (x0 << 8) & B[ES + 9];
  x1 |= ((x1 << 8) | (x0 >>> 24)) & B[ES + 10];
  x2 |= ((x2 << 8) | (x1 >>> 24)) & B[ES + 11];
  // shift 16
  x0 |= (x0 << 16) & B[ES + 12];
  x1 |= ((x1 << 16) | (x0 >>> 16)) & B[ES + 13];
  x2 |= ((x2 << 16) | (x1 >>> 16)) & B[ES + 14];
  // shift 32
  x1 |= x0 & B[ES + 16];
  x2 |= x1 & B[ES + 17];
  // shift 64
  x2 |= x0 & B[ES + 20];
  B[X] = x0; B[X + 1] = x1; B[X + 2] = x2;
}
const POW2TAB = new Float64Array(401);
for (let i = 0; i < 401; i++) POW2TAB[i] = Math.pow(2, i - 200);
function fastExp(x) {
  if (x > 100) x = 100; else if (x < -100) x = -100;
  const t = x * 1.4426950408889634;
  const i = Math.floor(t);
  const f = t - i;
  const p = 1 + f * (0.6931471805599453 + f * (0.2402265069591007 + f * (0.05550410866482158 + f * 0.009618129107628477)));
  return p * POW2TAB[i + 200];
}
function bsClosureR(B, X, ESR, T1) {
  let x0 = B[X], x1 = B[X + 1], x2 = B[X + 2];
  // shift 1
  x2 |= (x2 >>> 1) & B[ESR + 2];
  x1 |= ((x1 >>> 1) | (x2 << 31)) & B[ESR + 1];
  x0 |= ((x0 >>> 1) | (x1 << 31)) & B[ESR];
  // shift 2
  x2 |= (x2 >>> 2) & B[ESR + 5];
  x1 |= ((x1 >>> 2) | (x2 << 30)) & B[ESR + 4];
  x0 |= ((x0 >>> 2) | (x1 << 30)) & B[ESR + 3];
  // shift 4
  x2 |= (x2 >>> 4) & B[ESR + 8];
  x1 |= ((x1 >>> 4) | (x2 << 28)) & B[ESR + 7];
  x0 |= ((x0 >>> 4) | (x1 << 28)) & B[ESR + 6];
  // shift 8
  x2 |= (x2 >>> 8) & B[ESR + 11];
  x1 |= ((x1 >>> 8) | (x2 << 24)) & B[ESR + 10];
  x0 |= ((x0 >>> 8) | (x1 << 24)) & B[ESR + 9];
  // shift 16
  x2 |= (x2 >>> 16) & B[ESR + 14];
  x1 |= ((x1 >>> 16) | (x2 << 16)) & B[ESR + 13];
  x0 |= ((x0 >>> 16) | (x1 << 16)) & B[ESR + 12];
  // shift 32
  x1 |= x2 & B[ESR + 16];
  x0 |= x1 & B[ESR + 15];
  // shift 64
  x0 |= x2 & B[ESR + 18];
  B[X] = x0; B[X + 1] = x1; B[X + 2] = x2;
}

function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [W, H] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return { W, H, rows: lines.slice(1, 1 + H).map(clue), cols: lines.slice(1 + H, 1 + H + W).map(clue) };
}

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

class Solver {
  constructor(p) {
    this.W = p.W; this.H = p.H; this.N = p.W * p.H;
    this.grid = new Int8Array(this.N);
    this.lines = [];
    for (let y = 0; y < p.H; y++) {
      const idx = new Int32Array(p.W);
      for (let x = 0; x < p.W; x++) idx[x] = y * p.W + x;
      this.lines.push({ idx, clue: Int32Array.from(p.rows[y]) });
    }
    for (let x = 0; x < p.W; x++) {
      const idx = new Int32Array(p.H);
      for (let y = 0; y < p.H; y++) idx[y] = y * p.W + x;
      this.lines.push({ idx, clue: Int32Array.from(p.cols[x]) });
    }
    this.cellRow = new Int32Array(this.N);
    this.cellCol = new Int32Array(this.N);
    this.cellPosInRow = new Int32Array(this.N);
    this.cellPosInCol = new Int32Array(this.N);
    for (let y = 0; y < p.H; y++) for (let x = 0; x < p.W; x++) {
      const c = y * p.W + x;
      this.cellRow[c] = y; this.cellCol[c] = p.H + x;
      this.cellPosInRow[c] = x; this.cellPosInCol[c] = y;
    }
    const maxL = Math.max(p.W, p.H);
    let maxK = 0;
    for (const l of this.lines) maxK = Math.max(maxK, l.clue.length);
    this.maxL = maxL; this.maxK = maxK;
    this.buf = new Int8Array(maxL);
    this.eP = new Int32Array(maxL + 1);
    this.fP = new Int32Array(maxL + 1);
    this.cntA = new Float64Array(maxL + 1);
    this.rV = new Float64Array(maxL + 1);
    this.rDq = new Int32Array(maxL + 1);
    this.bpExt = null; // set after N known below
    this.cntB = new Float64Array(maxL + 1);
    this.F = new Uint8Array((maxK + 1) * (maxL + 1));
    this.B = new Uint8Array((maxK + 1) * (maxL + 2));
    this.CF = new Float64Array((maxK + 1) * (maxL + 1));
    this.CB = new Float64Array((maxK + 1) * (maxL + 2));
    this.canF = new Uint8Array(maxL);
    this.canE = new Uint8Array(maxL);
    this.diff = new Int32Array(maxL + 1);
    this.wDiff = new Float64Array(maxL + 1);
    this.lineTotal = new Float64Array(this.lines.length).fill(1);
    this.lineUnk = new Int32Array(this.lines.length);
    this.lineFilW = new Int32Array(this.lines.length * 3);
    this.lineEmpW = new Int32Array(this.lines.length * 3);
    this.lineVer = new Int32Array(this.lines.length);
    this.bpVer = new Int32Array(this.lines.length).fill(-1);
    this.bpLastIn = new Float64Array(this.lines.length * this.maxL);
    this.bpLastOut = new Float64Array(this.lines.length * this.maxL);
    this.countDirty = new Uint8Array(this.lines.length).fill(1);
    this.trail = [];
    this.queue = [];
    this.inQ = new Uint8Array(this.lines.length);
    this.work = 0;
    this.nodes = 0;
    this.probes = 0;
    this.unknowns = this.N;
    this.reasonLine = new Int32Array(this.N).fill(-2);
    this.assignPos = new Int32Array(this.N);
    this.decisionOf = new Int32Array(this.N).fill(-1);
    this.conflictLine = -1;
    this.confStamp = new Int32Array(this.N);
    this.confCur = 0;
    this.levelOf = new Int32Array(this.N);
    this.curLevel = 0;
    this.cdclActive = false;
    this.phase = new Int8Array(this.N);
    this.activity = new Float64Array(this.N);
    this.reasonNg = new Int32Array(this.N).fill(-1);
    this.heap = [];
    this.heapPos = new Int32Array(this.N).fill(-1);
    this.stamp = new Int32Array(this.N);
    this.stampVal = new Int8Array(this.N);
    this.stampCur = 0;
    // BP
    this.rowMsg = new Float64Array(this.N);
    this.colMsg = new Float64Array(this.N);
    this.belief = new Float64Array(this.N);
    this.bpExt = new Float64Array(this.N);
    this.bF = new Float64Array((maxK + 1) * (maxL + 1));
    this.bB = new Float64Array((maxK + 1) * (maxL + 2));
    this.logF = new Float64Array((maxK + 1) * (maxL + 1));
    this.logB = new Float64Array((maxK + 1) * (maxL + 2));
    this.bScaleF = new Float64Array(maxK + 1);
    this.bScaleB = new Float64Array(maxK + 1);
    this.pw = new Float64Array(maxL + 1);
    this.bw = new Float64Array(maxL);
    this.bOut = new Float64Array(maxL);
    this.blockW = new Float64Array(maxK * maxL);
    this.pLog = new Float64Array(maxK * maxL);
    this.fDiff = new Float64Array(maxL + 1);
    this.bpUnknownsAtLast = 0;
    this.thresh = 12;
    // components
    this.comp = new Int32Array(this.N);
    this.compSize = [];
    this.lineSeen = new Int32Array(this.lines.length);
    this.lineSeenCur = 0;
    // repair
    this.repCur = new Int8Array(this.N);
    this.repHard = new Int8Array(this.N);
    this.repCost = new Float64Array(this.lines.length);
    this.repCostIf0 = this.lines.map(l => new Float64Array(l.idx.length));
    this.repCostIf1 = this.lines.map(l => new Float64Array(l.idx.length));
    this.repDirty = new Uint8Array(this.lines.length).fill(1);
    this.repTotal = 0;
    this.rF = new Int32Array((maxK + 1) * (maxL + 1));
    this.rB = new Int32Array((maxK + 1) * (maxL + 2));
    this.rLineCur = new Int8Array(maxL);
    this.rLineHard = new Int8Array(maxL);
    this.rC0 = new Float64Array(maxL);
    this.rC1 = new Float64Array(maxL);
    this.rChoice = new Int8Array((maxK + 1) * (maxL + 1));
    this.rPF = new Float64Array((maxK + 1) * (maxL + 1));
    this.rEc = new Int32Array(maxL);
    this.repairBest = null;
    // line result cache: per line open-addressing hash table keyed by (filMask, empMask) words
    this.lineCache = this.lines.map(() => ({ tab: new Int32Array(4096 * 13), used: new Uint8Array(4096) }));
    this.rowAssigned = Array.from({ length: this.H }, () => []);
    this.colAssigned = Array.from({ length: this.W }, () => []);
    this.rowListPos = new Int32Array(this.N);
    this.colListPos = new Int32Array(this.N);
    this.heapDirty = false;
    this.cacheHits = 0;
    this.cacheMisses = 0;
    this.lineSolves = 0;
    this.maxK = maxK;
    this.bsBuf = new Uint32Array(54 + (maxK + 1) * 12 + maxK * 9 + 16);
    this.curFMask = 0n; this.curEMask = 0n;
  }

  enqueue(li) { if (!this.inQ[li]) { this.inQ[li] = 1; this.queue.push(li); } }
  enqueueAll() { for (let i = 0; i < this.lines.length; i++) this.enqueue(i); }

  assign(cell, v, skipLine = -1) {
    const cur = this.grid[cell];
    if (cur === v) return true;
    if (cur !== UNK) return false;
    this.grid[cell] = v;
    this.trail.push(cell);
    this.rowListPos[cell] = this.rowAssigned[this.cellRow[cell]].length;
    this.rowAssigned[this.cellRow[cell]].push(cell);
    this.colListPos[cell] = this.colAssigned[this.cellCol[cell] - this.H].length;
    this.colAssigned[this.cellCol[cell] - this.H].push(cell);
    this.reasonLine[cell] = skipLine;
    this.assignPos[cell] = this.trail.length - 1;
    this.levelOf[cell] = this.curLevel;
    if (this.cdclActive) this.phase[cell] = v;
    this.unknowns--;
    const r = this.cellRow[cell], c = this.cellCol[cell];
    this.lineUnk[r]--; this.lineUnk[c]--;
    {
      const pr = this.cellPosInRow[cell], pc = this.cellPosInCol[cell];
      const MW = v === FIL ? this.lineFilW : this.lineEmpW;
      MW[r * 3 + (pr >> 5)] |= 1 << (pr & 31);
      MW[c * 3 + (pc >> 5)] |= 1 << (pc & 31);
    }
    this.lineVer[r]++; this.lineVer[c]++;
    if (r !== skipLine) this.enqueue(r);
    if (c !== skipLine) this.enqueue(c);
    this.countDirty[r] = 1;
    this.countDirty[c] = 1;
    return true;
  }

  undo(to) {
    this._pendingContra = false;
    while (this.trail.length > to) {
      const c = this.trail.pop();
      this.rowAssigned[this.cellRow[c]].pop();
      this.colAssigned[this.cellCol[c] - this.H].pop();
      this.grid[c] = UNK;
      this.unknowns++;
      this.lineUnk[this.cellRow[c]]++; this.lineUnk[this.cellCol[c]]++;
      {
        const r2 = this.cellRow[c], c2 = this.cellCol[c];
        const pr = this.cellPosInRow[c], pc = this.cellPosInCol[c];
        this.lineFilW[r2 * 3 + (pr >> 5)] &= ~(1 << (pr & 31));
        this.lineFilW[c2 * 3 + (pc >> 5)] &= ~(1 << (pc & 31));
        this.lineEmpW[r2 * 3 + (pr >> 5)] &= ~(1 << (pr & 31));
        this.lineEmpW[c2 * 3 + (pc >> 5)] &= ~(1 << (pc & 31));
      }
      this.lineVer[this.cellRow[c]]++; this.lineVer[this.cellCol[c]]++;
      if (this.cdclActive) this.work += 25;
      if (this.cdclActive && this.heapPos[c] < 0) this.heapPush(c);
      this.countDirty[this.cellRow[c]] = 1;
      this.countDirty[this.cellCol[c]] = 1;
    }
    this.queue.length = 0;
    this.inQ.fill(0);
  }

  solveLine(li, needCounts) {
    const line = this.lines[li];
    const { idx, clue } = line;
    const L = idx.length, k = clue.length;
    const a = this.buf, eP = this.eP, fP = this.fP;
    for (let i = 0; i < L; i++) {
      const v = this.grid[idx[i]];
      a[i] = v;
      eP[i + 1] = eP[i] + (v === EMP ? 1 : 0);
      fP[i + 1] = fP[i] + (v === FIL ? 1 : 0);
    }
    const W1 = L + 1, W2 = L + 2;
    const F = this.F, B = this.B, CF = this.CF, CB = this.CB;
    if (needCounts) {
      for (let i = 0; i <= L; i++) { const ok = fP[i] === 0 ? 1 : 0; F[i] = ok; CF[i] = ok; }
      for (let j = 1; j <= k; j++) {
        const len = clue[j - 1], base = j * W1, pbase = (j - 1) * W1;
        F[base] = 0; CF[base] = 0;
        for (let i = 1; i <= L; i++) {
          let ok = 0, cnt = 0;
          if (a[i - 1] !== FIL && F[base + i - 1]) { ok = 1; cnt = CF[base + i - 1]; }
          const s = i - len;
          if (s >= 0 && eP[i] - eP[s] === 0) {
            if (j === 1) { if (F[s]) { ok = 1; cnt += CF[s]; } }
            else if (s >= 1 && a[s - 1] !== FIL && F[pbase + s - 1]) { ok = 1; cnt += CF[pbase + s - 1]; }
          }
          F[base + i] = ok;
          CF[base + i] = cnt > CAP ? CAP : cnt;
        }
      }
    } else {
      for (let i = 0; i <= L; i++) F[i] = fP[i] === 0 ? 1 : 0;
      for (let j = 1; j <= k; j++) {
        const len = clue[j - 1], base = j * W1, pbase = (j - 1) * W1;
        F[base] = 0;
        for (let i = 1; i <= L; i++) {
          let ok = a[i - 1] !== FIL && F[base + i - 1] ? 1 : 0;
          if (!ok) {
            const s = i - len;
            if (s >= 0 && eP[i] - eP[s] === 0) {
              if (j === 1) ok = F[s];
              else if (s >= 1 && a[s - 1] !== FIL) ok = F[pbase + s - 1];
            }
          }
          F[base + i] = ok;
        }
      }
    }
    this.work += (L + 1) * (k + 1) * (needCounts ? 5 : 3);
    if (!F[k * W1 + L]) return false;
    const kb = k * W2;
    if (needCounts) {
      for (let i = 0; i <= L; i++) { const ok = fP[L] - fP[i] === 0 ? 1 : 0; B[kb + i] = ok; CB[kb + i] = ok; }
      for (let j = k - 1; j >= 0; j--) {
        const len = clue[j], base = j * W2, nbase = (j + 1) * W2;
        B[base + L] = 0; CB[base + L] = 0;
        for (let i = L - 1; i >= 0; i--) {
          let ok = 0, cnt = 0;
          if (a[i] !== FIL && B[base + i + 1]) { ok = 1; cnt = CB[base + i + 1]; }
          const e = i + len;
          if (e <= L && eP[e] - eP[i] === 0) {
            if (j === k - 1) { if (B[kb + e]) { ok = 1; cnt += CB[kb + e]; } }
            else if (e < L && a[e] !== FIL && B[nbase + e + 1]) { ok = 1; cnt += CB[nbase + e + 1]; }
          }
          B[base + i] = ok;
          CB[base + i] = cnt > CAP ? CAP : cnt;
        }
      }
    } else {
      for (let i = 0; i <= L; i++) B[kb + i] = fP[L] - fP[i] === 0 ? 1 : 0;
      for (let j = k - 1; j >= 0; j--) {
        const len = clue[j], base = j * W2, nbase = (j + 1) * W2;
        B[base + L] = 0;
        for (let i = L - 1; i >= 0; i--) {
          let ok = a[i] !== FIL && B[base + i + 1] ? 1 : 0;
          if (!ok) {
            const e = i + len;
            if (e <= L && eP[e] - eP[i] === 0) {
              if (j === k - 1) ok = B[kb + e];
              else if (e < L && a[e] !== FIL) ok = B[nbase + e + 1];
            }
          }
          B[base + i] = ok;
        }
      }
    }
    const canF = this.canF, canE = this.canE, diff = this.diff, wDiff = this.wDiff;
    diff.fill(0, 0, L + 1);
    if (needCounts) wDiff.fill(0, 0, L + 1);
    for (let c = 0; c < L; c++) {
      if (a[c] === FIL) { canE[c] = 0; continue; }
      let ce = 0;
      for (let j = 0; j <= k; j++) {
        if (F[j * W1 + c] && B[j * W2 + c + 1]) { ce = 1; break; }
      }
      canE[c] = ce;
    }
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        const e = s + len;
        if (eP[e] - eP[s] !== 0) continue;
        if (j === 0) { if (!F[s]) continue; }
        else if (!(s >= 1 && a[s - 1] !== FIL && F[j * W1 + s - 1])) continue;
        if (j === k - 1) { if (!B[kb + e]) continue; }
        else if (!(e < L && a[e] !== FIL && B[(j + 1) * W2 + e + 1])) continue;
        diff[s]++; diff[e]--;
        if (needCounts) {
          const lc = j === 0 ? CF[s] : CF[j * W1 + s - 1];
          const rc = j === k - 1 ? CB[kb + e] : CB[(j + 1) * W2 + e + 1];
          let w = lc * rc; if (w > CAP) w = CAP;
          wDiff[s] += w; wDiff[e] -= w;
        }
      }
    }
    if (needCounts) this.lineTotal[li] = CF[k * W1 + L];
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += diff[c];
      canF[c] = a[c] === EMP ? 0 : (run > 0 ? 1 : 0);
      if (!canF[c] && !canE[c]) return false;
    }
    return true;
  }

  // Bitset exact line solver (3-word bitsets). Reads this.buf[0..L), clue.
  // Sets this.curF0..2 / curE0..2 word masks; returns ok.
  bitsetSolve(L, clue, f0, f1, f2, e0, e1, e2) {
    const k = clue.length;
    const B = this.bsBuf;
    const EC = 0, FC = 3, ES = 6, ESR = 27, T1 = 48, T2 = 51;
    const SPRE = 54, SL = SPRE + (this.maxK + 1) * 3, ST = SL + (this.maxK + 1) * 3;
    const RL = ST + this.maxK * 3, SR = RL + (this.maxK + 1) * 3, BM = SR + this.maxK * 3;
    const FM = BM + this.maxK * 3, EM = FM + 3;
    const cm0 = L >= 32 ? -1 : (1 << L) - 1;
    const cm1 = L >= 64 ? -1 : L > 32 ? (1 << (L - 32)) - 1 : 0;
    const cm2 = L > 64 ? (1 << (L - 64)) - 1 : 0;
    B[EC] = cm0 & ~f0; B[EC + 1] = cm1 & ~f1; B[EC + 2] = cm2 & ~f2;
    B[FC] = cm0 & ~e0; B[FC + 1] = cm1 & ~e1; B[FC + 2] = cm2 & ~e2;
    const anyFIL = (f0 | f1 | f2) !== 0;
    if (k === 0) {
      this.curF0 = 0; this.curF1 = 0; this.curF2 = 0;
      this.curE0 = B[EC]; this.curE1 = B[EC + 1]; this.curE2 = B[EC + 2];
      return !anyFIL;
    }
    bsShl(B, ES, EC, 1);
    for (let i = 1; i < 7; i++) {
      bsShl(B, T1, ES + (i - 1) * 3, 1 << (i - 1));
      const d = ES + i * 3, s = ES + (i - 1) * 3;
      B[d] = B[s] & B[T1]; B[d + 1] = B[s + 1] & B[T1 + 1]; B[d + 2] = B[s + 2] & B[T1 + 2];
    }
    B[ESR] = B[EC]; B[ESR + 1] = B[EC + 1]; B[ESR + 2] = B[EC + 2];
    for (let i = 1; i < 7; i++) {
      bsShr(B, T1, ESR + (i - 1) * 3, 1 << (i - 1));
      const d = ESR + i * 3, s = ESR + (i - 1) * 3;
      B[d] = B[s] & B[T1]; B[d + 1] = B[s + 1] & B[T1 + 1]; B[d + 2] = B[s + 2] & B[T1 + 2];
    }
    for (let j = 0; j < k; j++) {
      const dst = BM + j * 3, len = clue[j];
      B[dst] = B[FC]; B[dst + 1] = B[FC + 1]; B[dst + 2] = B[FC + 2];
      let m = 1;
      while (m < len) {
        const b = Math.min(m, len - m);
        bsShr(B, T1, dst, b);
        B[dst] &= B[T1]; B[dst + 1] &= B[T1 + 1]; B[dst + 2] &= B[T1 + 2];
        m += b;
      }
    }
    // forward
    B[T2] = 1; B[T2 + 1] = 0; B[T2 + 2] = 0;
    bsClosure(B, T2, ES, T1);
    B[SPRE] = B[T2]; B[SPRE + 1] = B[T2 + 1]; B[SPRE + 2] = B[T2 + 2];
    let feasible = false;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      const st = ST + j * 3, bm = BM + j * 3;
      B[st] = B[T2] & B[bm]; B[st + 1] = B[T2 + 1] & B[bm + 1]; B[st + 2] = B[T2 + 2] & B[bm + 2];
      if ((B[st] | B[st + 1] | B[st + 2]) === 0) return false;
      bsShl(B, T2, st, len); // ends in T2
      const sp = SPRE + (j + 1) * 3;
      B[sp] = B[T2]; B[sp + 1] = B[T2 + 1]; B[sp + 2] = B[T2 + 2];
      bsClosure(B, sp, ES, T1);
      if (j === k - 1) feasible = ((B[sp + (L >> 5)] >>> (L & 31)) & 1) === 1;
      // S_{j+1} = Spre & ((Spre<<1) & Es0): gaps reachable with >=1 separator cell consumed
      bsShl(B, T1, sp, 1);
      B[T2] = B[sp] & B[T1] & B[ES];
      B[T2 + 1] = B[sp + 1] & B[T1 + 1] & B[ES + 1];
      B[T2 + 2] = B[sp + 2] & B[T1 + 2] & B[ES + 2];
    }
    if (!feasible) return false;
    // backward
    B[T2] = 0; B[T2 + 1] = 0; B[T2 + 2] = 0;
    B[T2 + (L >> 5)] |= 1 << (L & 31);
    bsClosureR(B, T2, ESR, T1);
    const rlk = RL + k * 3;
    B[rlk] = B[T2]; B[rlk + 1] = B[T2 + 1]; B[rlk + 2] = B[T2 + 2];
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j];
      bsShr(B, T1, T2, 1);
      B[T1] &= B[EC]; B[T1 + 1] &= B[EC + 1]; B[T1 + 2] &= B[EC + 2];
      if (((B[T2 + (L >> 5)] >>> (L & 31)) & 1) === 1) B[T1 + (L >> 5)] |= 1 << (L & 31);
      bsShr(B, T1, T1, len);
      const sr = SR + j * 3, bm = BM + j * 3;
      B[sr] = B[bm] & B[T1]; B[sr + 1] = B[bm + 1] & B[T1 + 1]; B[sr + 2] = B[bm + 2] & B[T1 + 2];
      if ((B[sr] | B[sr + 1] | B[sr + 2]) === 0) return false;
      B[T2] = B[sr]; B[T2 + 1] = B[sr + 1]; B[T2 + 2] = B[sr + 2];
      bsClosureR(B, T2, ESR, T1);
      const rl = RL + j * 3;
      B[rl] = B[T2]; B[rl + 1] = B[T2 + 1]; B[rl + 2] = B[T2 + 2];
    }
    B[EM] = 0; B[EM + 1] = 0; B[EM + 2] = 0;
    for (let j = 0; j <= k; j++) {
      bsShr(B, T1, RL + j * 3, 1);
      const sp = SPRE + j * 3;
      B[EM] |= B[T1] & B[sp]; B[EM + 1] |= B[T1 + 1] & B[sp + 1]; B[EM + 2] |= B[T1 + 2] & B[sp + 2];
    }
    B[EM] &= B[EC]; B[EM + 1] &= B[EC + 1]; B[EM + 2] &= B[EC + 2];
    B[FM] = 0; B[FM + 1] = 0; B[FM + 2] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      const st = ST + j * 3, sr = SR + j * 3;
      B[T1] = B[st] & B[sr]; B[T1 + 1] = B[st + 1] & B[sr + 1]; B[T1 + 2] = B[st + 2] & B[sr + 2];
      let m = 1;
      while (m < len) {
        const b = Math.min(m, len - m);
        bsShl(B, T2, T1, b);
        B[T1] |= B[T2]; B[T1 + 1] |= B[T2 + 1]; B[T1 + 2] |= B[T2 + 2];
        m += b;
      }
      B[FM] |= B[T1]; B[FM + 1] |= B[T1 + 1]; B[FM + 2] |= B[T1 + 2];
    }
    this.curF0 = B[FM] & B[FC]; this.curF1 = B[FM + 1] & B[FC + 1]; this.curF2 = B[FM + 2] & B[FC + 2];
    this.curE0 = B[EM]; this.curE1 = B[EM + 1]; this.curE2 = B[EM + 2];
    return true;
  }

  // Cached line solve (fast path): key = line cell state string. Sets curF0..2/curE0..2, returns ok.

  // Cached line solve (fast path): key = line cell state string. Sets this.curFMask/curEMask, returns ok.
  solveLineCached(li) {
    const line = this.lines[li];
    const { idx, clue } = line;
    const L = idx.length;
    const f0 = this.lineFilW[li * 3], f1 = this.lineFilW[li * 3 + 1], f2 = this.lineFilW[li * 3 + 2];
    const e0 = this.lineEmpW[li * 3], e1 = this.lineEmpW[li * 3 + 1], e2 = this.lineEmpW[li * 3 + 2];
    const cache = this.lineCache[li];
    const tab = cache.tab, used = cache.used;
    const h0 = (Math.imul(f0, 2654435761) ^ Math.imul(f1, 40503) ^ Math.imul(f2, 65599) ^ Math.imul(e0, 12207031) ^ Math.imul(e1, 2971215073) ^ Math.imul(e2, 362437)) & 4095;
    let h = h0;
    for (let probe = 0; probe < 24; probe++) {
      const o = h * 13;
      if (!used[h]) break;
      if (tab[o] === f0 && tab[o + 1] === f1 && tab[o + 2] === f2 && tab[o + 3] === e0 && tab[o + 4] === e1 && tab[o + 5] === e2) {
        this.cacheHits++;
        this.work += 15;
        this.curF0 = tab[o + 7]; this.curF1 = tab[o + 8]; this.curF2 = tab[o + 9];
        this.curE0 = tab[o + 10]; this.curE1 = tab[o + 11]; this.curE2 = tab[o + 12];
        return tab[o + 6] === 1;
      }
      h = (h + 1) & 4095;
    }
    h = h0; // probe exhausted: overwrite home slot
    this.cacheMisses++;
    this.lineSolves++;
    this.work += ((L + 1) * (clue.length + 1) >> 2) + 40;
    const ok = this.bitsetSolve(L, clue, f0, f1, f2, e0, e1, e2);
    const o = h * 13;
    used[h] = 1;
    tab[o] = f0; tab[o + 1] = f1; tab[o + 2] = f2; tab[o + 3] = e0; tab[o + 4] = e1; tab[o + 5] = e2;
    tab[o + 6] = ok ? 1 : 0;
    tab[o + 7] = this.curF0; tab[o + 8] = this.curF1; tab[o + 9] = this.curF2;
    tab[o + 10] = this.curE0; tab[o + 11] = this.curE1; tab[o + 12] = this.curE2;
    return ok;
  }

  propagate(budget, cap = Infinity) {
    let solves = 0;
    while (this.queue.length) {
      if (this.work > budget) return 'budget';
      if (solves >= cap) return 'capped';
      const li = this.queue.pop();
      this.inQ[li] = 0;
      solves++;
      const line = this.lines[li];
      if (!this.solveLineCached(li)) { this.conflictLine = li; return 'contra'; }
      const { idx } = line;
      const f0 = this.curF0, f1 = this.curF1, f2 = this.curF2;
      const e0 = this.curE0, e1 = this.curE1, e2 = this.curE2;
      for (let c = 0; c < idx.length; c++) {
        const cell = idx[c];
        if (this.grid[cell] !== UNK) continue;
        const w = c >> 5, b = c & 31;
        const f = ((w === 0 ? f0 : w === 1 ? f1 : f2) >>> b) & 1;
        const e = ((w === 0 ? e0 : w === 1 ? e1 : e2) >>> b) & 1;
        if (f && !e) { if (!this.assign(cell, FIL, li)) return 'contra'; }
        else if (e && !f) { if (!this.assign(cell, EMP, li)) return 'contra'; }
      }
    }
    return 'ok';
  }

  // Fast capped placement count O(kL): A_j(g) = ways blocks[0..j) fit in [0,g).
  countPlacements(li) {
    const line = this.lines[li];
    const { idx, clue } = line;
    const L = idx.length, k = clue.length;
    const a = this.buf, eP = this.eP, fP = this.fP;
    for (let i = 0; i < L; i++) a[i] = this.grid[idx[i]];
    eP[0] = 0; fP[0] = 0;
    for (let i = 0; i < L; i++) {
      eP[i + 1] = eP[i] + (a[i] !== FIL ? 1 : 0);
      fP[i + 1] = fP[i] + (a[i] !== EMP ? 1 : 0);
    }
    this.work += ((L + 1) * (k + 1) >> 2) + 20;
    if (k === 0) return this.gridHasFil(idx) ? 0 : 1;
    const CAPC = 1e6;
    let prev = this.cntA, cur = this.cntB;
    for (let g = 0; g <= L; g++) prev[g] = eP[g] === g ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      cur[0] = 0;
      for (let g = 1; g <= L; g++) {
        let v = a[g - 1] !== FIL ? cur[g - 1] : 0;
        const s0 = g - len;
        if (s0 >= 0 && fP[g] - fP[s0] === len) {
          if (j === 1) { if (eP[s0] === s0) v += 1; }
          else if (s0 >= 1 && a[s0 - 1] !== FIL) v += prev[s0 - 1];
        }
        cur[g] = v > CAPC ? CAPC : v;
      }
      const t = prev; prev = cur; cur = t;
    }
    return prev[L];
  }

  gridHasFil(idx) {
    for (let i = 0; i < idx.length; i++) if (this.grid[idx[i]] === FIL) return true;
    return false;
  }

  refreshCounts() {
    for (let li = 0; li < this.lines.length; li++) {
      if (this.countDirty[li]) { this.lineTotal[li] = this.countPlacements(li); this.countDirty[li] = 0; }
    }
  }

  placements(li, cap) {
    const line = this.lines[li];
    const { idx, clue } = line;
    const L = idx.length, k = clue.length;
    if (!this.solveLine(li, false)) return [];
    const F = this.F, B = this.B, a = this.buf, eP = this.eP;
    const W1 = L + 1, W2 = L + 2, kb = k * W2;
    const out = [];
    const cur = new Int8Array(L).fill(EMP);
    const rec = (j, pos) => {
      if (out.length > cap) return;
      if (j === k) {
        if (B[kb + pos]) out.push(cur.slice());
        return;
      }
      const len = clue[j];
      for (let s = pos; s + len <= L; s++) {
        const e = s + len;
        let blocked = false;
        for (let c = pos; c < s; c++) if (a[c] === FIL) { blocked = true; break; }
        if (blocked) break;
        if (eP[e] - eP[s] !== 0) continue;
        if (j === 0) { if (!F[s]) continue; }
        else if (!(s >= 1 && a[s - 1] !== FIL && F[j * W1 + s - 1])) continue;
        if (j === k - 1) { if (!B[kb + e]) continue; }
        else if (!(e < L && a[e] !== FIL && B[(j + 1) * W2 + e + 1])) continue;
        for (let c = s; c < e; c++) cur[c] = FIL;
        rec(j + 1, e + 1 > L ? L : e + 1);
        for (let c = s; c < e; c++) cur[c] = EMP;
        if (out.length > cap) return;
      }
    };
    rec(0, 0);
    return out.length > cap ? null : out;
  }

  // ---- BP ----
  bpLine(li) {
    const line = this.lines[li];
    const { idx, clue } = line;
    const L = idx.length, k = clue.length;
    if (this.lineUnk[li] === 0) {
      this.work += 30;
      for (let i = 0; i < L; i++) this.bOut[i] = this.grid[idx[i]] === FIL ? 25 : -25;
      return;
    }
    const a = this.buf, eP = this.eP, fP = this.fP, pw = this.pw, bw = this.bw, blockW = this.blockW;
    for (let i = 0; i < L; i++) {
      const v = this.grid[idx[i]];
      a[i] = v;
      eP[i + 1] = eP[i] + (v === EMP ? 1 : 0);
      fP[i + 1] = fP[i] + (v === FIL ? 1 : 0);
      pw[i + 1] = pw[i] + bw[i];
    }
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      for (let s = 0; s + len <= L; s++) {
        if (eP[s + len] - eP[s] !== 0) { blockW[j * L + s] = 0; continue; }
        let d = pw[s + len] - pw[s];
        if (d > 100) d = 100; else if (d < -100) d = -100;
        blockW[j * L + s] = fastExp(d);
      }
    }
    const W1 = L + 1, W2 = L + 2;
    const F = this.bF, B = this.bB, sF = this.bScaleF, sB = this.bScaleB;
    F[0] = 1; sF[0] = 0;
    for (let i = 1; i <= L; i++) F[i] = a[i - 1] !== FIL ? F[i - 1] : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1], base = j * W1, pbase = (j - 1) * W1, bwBase = (j - 1) * L;
      F[base] = 0;
      let mx = 0;
      for (let i = 1; i <= L; i++) {
        let v = a[i - 1] !== FIL ? F[base + i - 1] : 0;
        const s = i - len;
        if (s >= 0) {
          const bwv = blockW[bwBase + s];
          if (bwv > 0) {
            let prev = 0;
            if (j === 1) prev = F[s];
            else if (s >= 1 && a[s - 1] !== FIL) prev = F[pbase + s - 1];
            if (prev > 0) v += prev * bwv;
          }
        }
        F[base + i] = v;
        if (v > mx) mx = v;
      }
      if (mx > 0) {
        const inv = 1 / mx;
        for (let i = 0; i <= L; i++) F[base + i] *= inv;
        sF[j] = sF[j - 1] + Math.log(mx);
      } else sF[j] = sF[j - 1];
    }
    const kb = k * W2;
    B[kb + L] = 1; sB[k] = 0;
    for (let i = L - 1; i >= 0; i--) B[kb + i] = a[i] !== FIL ? B[kb + i + 1] : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j], base = j * W2, nbase = (j + 1) * W2, bwBase = j * L;
      B[base + L] = 0;
      let mx = 0;
      for (let i = L - 1; i >= 0; i--) {
        let v = a[i] !== FIL ? B[base + i + 1] : 0;
        const e = i + len;
        if (e <= L) {
          const bwv = blockW[bwBase + i];
          if (bwv > 0) {
            let nxt = 0;
            if (j === k - 1) nxt = B[kb + e];
            else if (e < L && a[e] !== FIL) nxt = B[nbase + e + 1];
            if (nxt > 0) v += nxt * bwv;
          }
        }
        B[base + i] = v;
        if (v > mx) mx = v;
      }
      if (mx > 0) {
        const inv = 1 / mx;
        for (let i = 0; i <= L; i++) B[base + i] *= inv;
        sB[j] = sB[j + 1] + Math.log(mx);
      } else sB[j] = sB[j + 1];
    }
    this.work += (L + 1) * (k + 1) * 5;
    const out = this.bOut, fDiff = this.fDiff;
    // common scale G: max over j of (sF[j]+sB[j+1]+maxPwDiff_j) and (sF[j]+sB[j])
    let G = NEG;
    const pScale = this.pLog; // reuse as per-j scale storage (first k entries)
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      let maxPw = NEG;
      for (let s = 0; s + len <= L; s++) {
        if (blockW[j * L + s] > 0) { const d = pw[s + len] - pw[s]; if (d > maxPw) maxPw = d; }
      }
      const v = sF[j] + sB[j + 1] + (maxPw === NEG ? 0 : maxPw);
      if (v > G) G = v;
    }
    for (let j = 0; j <= k; j++) {
      const v = sF[j] + sB[j];
      if (v > G) G = v;
    }
    if (G === NEG) { out.fill(0, 0, L); return; }
    for (let j = 0; j < k; j++) pScale[j] = Math.exp(sF[j] + sB[j + 1] - G);
    const eScale = this.logF; // reuse first k+1 entries
    for (let j = 0; j <= k; j++) eScale[j] = Math.exp(sF[j] + sB[j] - G);
    fDiff.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clue[j], ps = pScale[j];
      for (let s = 0; s + len <= L; s++) {
        const bwv = blockW[j * L + s];
        if (bwv <= 0) continue;
        const e = s + len;
        let lv = 0;
        if (j === 0) lv = F[s];
        else if (s >= 1 && a[s - 1] !== FIL) lv = F[j * W1 + s - 1];
        if (!(lv > 0)) continue;
        let rv = 0;
        if (j === k - 1) rv = B[kb + e];
        else if (e < L && a[e] !== FIL) rv = B[(j + 1) * W2 + e + 1];
        if (!(rv > 0)) continue;
        const w = ps * lv * bwv * rv;
        fDiff[s] += w; fDiff[e] -= w;
      }
    }
    let fillW = 0;
    for (let c = 0; c < L; c++) {
      fillW += fDiff[c];
      if (a[c] === FIL) { out[c] = 25; continue; }
      if (a[c] === EMP) { out[c] = -25; continue; }
      let empW = 0;
      for (let j = 0; j <= k; j++) {
        const fv = F[j * W1 + c], bv = B[j * W2 + c + 1];
        if (fv > 0 && bv > 0) empW += eScale[j] * fv * bv;
      }
      let m;
      if (fillW <= 0 && empW <= 0) m = 0;
      else if (fillW <= 0) m = -25;
      else if (empW <= 0) m = 25;
      else m = Math.log(fillW) - bw[c] - Math.log(empW);
      out[c] = m > 25 ? 25 : m < -25 ? -25 : m;
    }
  }

  // Residual BP: skip line recomputation when inputs barely changed and grid state same.
  bpLineCached(li) {
    const L = this.lines[li].idx.length;
    const base = li * this.maxL;
    if (this.bpVer[li] === this.lineVer[li]) {
      let mx = 0;
      for (let i = 0; i < L; i++) {
        const d = Math.abs(this.bw[i] - this.bpLastIn[base + i]);
        if (d > mx) { mx = d; if (mx >= 0.03) break; }
      }
      if (mx < 0.03) {
        this.work += 40;
        for (let i = 0; i < L; i++) this.bOut[i] = this.bpLastOut[base + i];
        return;
      }
    }
    this.bpLine(li);
    this.bpVer[li] = this.lineVer[li];
    for (let i = 0; i < L; i++) { this.bpLastIn[base + i] = this.bw[i]; this.bpLastOut[base + i] = this.bOut[i]; }
  }

  runBP(iters, damping, budget, reinf = 0) {
    const { W, H } = this;
    let maxChange = 0;
    const ext = this.bpExt;
    if (reinf > 0) ext.fill(0);
    let reinfCur = reinf;
    for (let it = 0; it < iters; it++) {
      if (this.work > budget) break;
      maxChange = 0;
      for (let y = 0; y < H; y++) {
        for (let x = 0; x < W; x++) { const i = y * W + x; this.bw[x] = this.colMsg[i] + (reinf > 0 ? ext[i] : 0); }
        this.bpLineCached(y);
        for (let x = 0; x < W; x++) {
          const i = y * W + x;
          const nv = damping * this.rowMsg[i] + (1 - damping) * this.bOut[x];
          const d = Math.abs(nv - this.rowMsg[i]);
          if (d > maxChange) maxChange = d;
          this.rowMsg[i] = nv;
        }
      }
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) { const i = y * W + x; this.bw[y] = this.rowMsg[i] + (reinf > 0 ? ext[i] : 0); }
        this.bpLineCached(H + x);
        for (let y = 0; y < H; y++) {
          const i = y * W + x;
          const nv = damping * this.colMsg[i] + (1 - damping) * this.bOut[y];
          const d = Math.abs(nv - this.colMsg[i]);
          if (d > maxChange) maxChange = d;
          this.colMsg[i] = nv;
        }
      }
      if (reinf > 0) {
        for (let i = 0; i < this.N; i++) {
          if (this.grid[i] !== UNK) continue;
          const m = Math.tanh((this.rowMsg[i] + this.colMsg[i]) * 0.5);
          ext[i] = Math.max(-8, Math.min(8, ext[i] + reinfCur * m));
        }
        reinfCur = Math.min(0.6, reinfCur * 1.12);
      }
      if (maxChange < 0.02 && reinf === 0) break;
    }
    for (let i = 0; i < this.N; i++) {
      this.belief[i] = this.grid[i] === FIL ? 30 : this.grid[i] === EMP ? -30 : this.rowMsg[i] + this.colMsg[i];
    }
    this.bpUnknownsAtLast = this.unknowns;
    return maxChange;
  }

  // ---- Repair ----
  repLineCosts(li) {
    const line = this.lines[li];
    const { idx, clue } = line;
    const L = idx.length, k = clue.length;
    const cur = this.rLineCur, hard = this.rLineHard;
    for (let i = 0; i < L; i++) { cur[i] = this.repCur[idx[i]]; hard[i] = this.repHard[idx[i]]; }
    const W1 = L + 1, W2 = L + 2;
    const F = this.rF, B = this.rB;
    const INF = 1e9;
    const zeroPref = this.eP, hardEmpPref = this.fP;
    // reuse eP/fP buffers as prefix arrays (sizes ok)
    zeroPref[0] = 0; hardEmpPref[0] = 0;
    for (let i = 0; i < L; i++) {
      zeroPref[i + 1] = zeroPref[i] + (cur[i] === 0 ? 1 : 0);
      hardEmpPref[i + 1] = hardEmpPref[i] + (hard[i] === 0 ? 1 : 0);
    }
    const ec = this.rEc;
    for (let i = 0; i < L; i++) ec[i] = hard[i] === 1 ? INF : (cur[i] === 1 ? 1 : 0);
    F[0] = 0;
    for (let i = 1; i <= L; i++) F[i] = (F[i - 1] >= INF || ec[i - 1] >= INF) ? INF : F[i - 1] + ec[i - 1];
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1], base = j * W1, pbase = (j - 1) * W1;
      F[base] = INF;
      for (let i = 1; i <= L; i++) {
        let v = INF;
        if (F[base + i - 1] < INF && ec[i - 1] < INF) v = F[base + i - 1] + ec[i - 1];
        const s = i - len;
        if (s >= 0 && hardEmpPref[i] - hardEmpPref[s] === 0) {
          const bc = zeroPref[i] - zeroPref[s];
          let prev = INF;
          if (j === 1) prev = F[s];
          else if (s >= 1 && ec[s - 1] < INF && F[pbase + s - 1] < INF) prev = F[pbase + s - 1] + ec[s - 1];
          if (prev < INF && prev + bc < v) v = prev + bc;
        }
        F[base + i] = v;
      }
    }
    const kb = k * W2;
    B[kb + L] = 0;
    for (let i = L - 1; i >= 0; i--) B[kb + i] = (B[kb + i + 1] >= INF || ec[i] >= INF) ? INF : B[kb + i + 1] + ec[i];
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j], base = j * W2, nbase = (j + 1) * W2;
      B[base + L] = INF;
      for (let i = L - 1; i >= 0; i--) {
        let v = INF;
        if (B[base + i + 1] < INF && ec[i] < INF) v = B[base + i + 1] + ec[i];
        const e = i + len;
        if (e <= L && hardEmpPref[e] - hardEmpPref[i] === 0) {
          const bc = zeroPref[e] - zeroPref[i];
          let nxt = INF;
          if (j === k - 1) nxt = B[kb + e];
          else if (e < L && ec[e] < INF && B[nbase + e + 1] < INF) nxt = B[nbase + e + 1] + ec[e];
          if (nxt < INF && nxt + bc < v) v = nxt + bc;
        }
        B[base + i] = v;
      }
    }
    this.work += (L + 1) * (k + 1);
    const costIf0 = this.repCostIf0[li], costIf1 = this.repCostIf1[li];
    for (let c = 0; c < L; c++) {
      let best = INF;
      if (ec[c] < INF) {
        for (let j = 0; j <= k; j++) {
          const av = F[j * W1 + c], bv = B[j * W2 + c + 1];
          if (av < INF && bv < INF && av + ec[c] + bv < best) best = av + ec[c] + bv;
        }
      }
      costIf0[c] = best;
    }
    // costIf1 via per-block placement values + sliding-window minima O(kL)
    for (let c = 0; c < L; c++) costIf1[c] = INF;
    const V = this.rV, dq = this.rDq;
    for (let j = 0; j < k; j++) {
      const len = clue[j];
      const sMax = L - len;
      for (let s = 0; s <= sMax; s++) {
        const e = s + len;
        let v = INF;
        if (hardEmpPref[e] - hardEmpPref[s] === 0) {
          let left = INF, right = INF;
          if (j === 0) left = F[s];
          else if (s >= 1 && ec[s - 1] < INF && F[j * W1 + s - 1] < INF) left = F[j * W1 + s - 1] + ec[s - 1];
          if (left < INF) {
            if (j === k - 1) right = B[kb + e];
            else if (e < L && ec[e] < INF && B[(j + 1) * W2 + e + 1] < INF) right = B[(j + 1) * W2 + e + 1] + ec[e];
            if (right < INF) v = left + (zeroPref[e] - zeroPref[s]) + right;
          }
        }
        V[s] = v;
      }
      let dh = 0, dt = 0; // deque in dq[dh..dt)
      for (let c = 0; c < L; c++) {
        const sIn = Math.min(c, sMax);
        if (c <= sMax) {
          while (dt > dh && V[dq[dt - 1]] >= V[sIn]) dt--;
          dq[dt++] = sIn;
        }
        while (dt > dh && dq[dh] < c - len + 1) dh++;
        if (dt > dh && V[dq[dh]] < costIf1[c]) costIf1[c] = V[dq[dh]];
      }
    }
    const newCost = F[k * W1 + L];
    this.repTotal += newCost - this.repCost[li];
    this.repCost[li] = newCost;
    this.repDirty[li] = 0;
  }

  repEnsure(li) { if (this.repDirty[li]) this.repLineCosts(li); }
  repEnsureAll() { for (let li = 0; li < this.lines.length; li++) this.repEnsure(li); }

  repBestPlacement(li) {
    const line = this.lines[li];
    const { idx, clue } = line;
    const L = idx.length, k = clue.length;
    const c0 = this.rC0, c1 = this.rC1, hard = this.rLineHard;
    for (let i = 0; i < L; i++) hard[i] = this.repHard[idx[i]];
    const W1 = L + 1;
    const INF = 1e18;
    const F = this.rPF, choice = this.rChoice;
    const pref1 = new Float64Array(L + 1);
    const hardEmpPref = this.fP;
    hardEmpPref[0] = 0;
    for (let i = 0; i < L; i++) {
      pref1[i + 1] = pref1[i] + c1[i];
      hardEmpPref[i + 1] = hardEmpPref[i] + (hard[i] === 0 ? 1 : 0);
    }
    F[0] = 0;
    for (let i = 1; i <= L; i++) F[i] = hard[i - 1] !== 1 ? F[i - 1] + c0[i - 1] : INF;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1], base = j * W1, pbase = (j - 1) * W1;
      F[base] = INF;
      for (let i = 1; i <= L; i++) {
        let v = hard[i - 1] !== 1 ? F[base + i - 1] + c0[i - 1] : INF;
        let ch = 0;
        const s = i - len;
        if (s >= 0 && hardEmpPref[i] - hardEmpPref[s] === 0) {
          let prev = INF;
          if (j === 1) prev = F[s];
          else if (s >= 1 && hard[s - 1] !== 1) prev = F[pbase + s - 1] + c0[s - 1];
          if (prev < INF) {
            const cand = prev + (pref1[i] - pref1[s]);
            if (cand < v) { v = cand; ch = 1; }
          }
        }
        F[base + i] = v;
        choice[base + i] = ch;
      }
    }
    this.work += (L + 1) * (k + 1) * 2;
    if (F[k * W1 + L] >= INF) return null;
    const pl = new Int8Array(L);
    let j = k, i = L;
    while (j > 0) {
      if (choice[j * W1 + i] === 1) {
        const len = clue[j - 1], s = i - len;
        for (let c = s; c < i; c++) pl[c] = 1;
        i = j === 1 ? s : s - 1;
        j--;
      } else i--;
    }
    return pl;
  }

  repair(budget, sweeps, seed) {
    const { W, H } = this;
    const repairCap = Math.min(budget, this.work + Math.max(9000000, (budget - this.work) * 0.3));
    for (let i = 0; i < this.N; i++) {
      if (this.grid[i] === FIL) { this.repCur[i] = 1; this.repHard[i] = 1; }
      else if (this.grid[i] === EMP) { this.repCur[i] = 0; this.repHard[i] = 0; }
      else { this.repCur[i] = this.belief[i] >= 0 ? 1 : 0; this.repHard[i] = -1; }
    }
    this.repDirty.fill(1);
    this.repCost.fill(0);
    this.repTotal = 0;
    this.repEnsureAll();
    let bestCost = this.repTotal;
    const best = this.repCur.slice();
    const rnd = mulberry32(seed);
    let sinceImprove = 0;
    let plateau = 0;
    const order = this.lines.map((_, i) => i);
    for (let sweep = 0; sweep < sweeps && this.repTotal > 0; sweep++) {
      if (this.work > repairCap) break;
      const prevBest = bestCost;
      this.repEnsureAll();
      order.sort((x, y) => this.repCost[y] - this.repCost[x] || x - y);
      let improved = false;
      for (const li of order) {
        if (this.work > repairCap) break;
        if (this.repTotal === 0) break;
        const line = this.lines[li];
        const L = line.idx.length;
        // ensure perp lines, build costs
        let delta = -this.repCost[li];
        for (let i = 0; i < L; i++) {
          const cell = line.idx[i];
          const perp = li < H ? this.cellCol[cell] : this.cellRow[cell];
          this.repEnsure(perp);
          const pos = li < H ? this.cellPosInCol[cell] : this.cellPosInRow[cell];
          const cur = this.repCur[cell];
          const bel = Math.max(-20, Math.min(20, this.belief[cell])) * 0.001;
          this.rC0[i] = this.repCostIf0[perp][pos] - (cur !== 0 ? 1 : 0) + bel;
          this.rC1[i] = this.repCostIf1[perp][pos] - (cur !== 1 ? 1 : 0) - bel;
          delta -= this.repCost[perp];
        }
        const pl = this.repBestPlacement(li);
        if (!pl) continue;
        for (let i = 0; i < L; i++) delta += pl[i] ? this.rC1[i] : this.rC0[i];
        if (delta > 0.01) continue;
        let changed = false;
        for (let i = 0; i < L; i++) if (this.repCur[line.idx[i]] !== pl[i]) { changed = true; break; }
        if (!changed) continue;
        for (let i = 0; i < L; i++) {
          const cell = line.idx[i];
          if (this.repCur[cell] !== pl[i]) {
            this.repCur[cell] = pl[i];
            this.repDirty[li < H ? this.cellCol[cell] : this.cellRow[cell]] = 1;
          }
        }
        this.repDirty[li] = 1;
        const before = this.repTotal;
        this.repEnsureAll();
        if (this.repTotal < before) improved = true;
        if (this.repTotal < bestCost) { bestCost = this.repTotal; best.set(this.repCur); }
      }
      if (this.repTotal === 0) break;
      if (bestCost < prevBest) plateau = 0; else plateau++;
      if (plateau >= 9) break;
      if (improved) sinceImprove = 0; else sinceImprove++;
      if (sinceImprove >= 2) {
        this.repCur.set(best);
        this.repDirty.fill(1);
        this.repEnsureAll();
        const badCells = [];
        for (let li = 0; li < this.lines.length; li++) {
          if (this.repCost[li] > 0) {
            const idx = this.lines[li].idx;
            for (let i = 0; i < idx.length; i++) if (this.repHard[idx[i]] < 0) badCells.push(idx[i]);
          }
        }
        if (!badCells.length) break;
        const flips = Math.min(badCells.length, 3 + Math.floor(rnd() * 7));
        for (let f = 0; f < flips; f++) {
          const c = badCells[Math.floor(rnd() * badCells.length)];
          this.repCur[c] = this.repCur[c] ? 0 : 1;
          this.repDirty[this.cellRow[c]] = 1;
          this.repDirty[this.cellCol[c]] = 1;
        }
        this.repEnsureAll();
        sinceImprove = 0;
      }
    }
    if (bestCost === 0) {
      for (let i = 0; i < this.N; i++) {
        if (this.grid[i] === UNK) this.assign(i, best[i] ? FIL : EMP);
      }
      const st = this.propagate(budget);
      return st === 'ok' && this.unknowns === 0 && this.verify();
    }
    this.repairBest = best;
    for (let i = 0; i < this.N; i++) {
      if (this.grid[i] === UNK) this.belief[i] += best[i] ? 3 : -3;
    }
    return false;
  }


  // WalkSAT-style local search: single-cell flips guided by line-cost deltas, with noise,
  // tabu and restarts. Shares repair's cost machinery. Returns true if solved.
  walkRepair(budget, seed) {
    const { W, H } = this;
    const cap = Math.min(budget, this.work + Math.max(6000000, (budget - this.work) * 0.2));
    for (let i = 0; i < this.N; i++) {
      if (this.grid[i] === FIL) { this.repCur[i] = 1; this.repHard[i] = 1; }
      else if (this.grid[i] === EMP) { this.repCur[i] = 0; this.repHard[i] = 0; }
      else { this.repCur[i] = this.belief[i] >= 0 ? 1 : 0; this.repHard[i] = -1; }
    }
    this.repDirty.fill(1);
    this.repCost.fill(0);
    this.repTotal = 0;
    this.repEnsureAll();
    let bestCost = this.repTotal;
    const best = this.repCur.slice();
    const rnd = mulberry32(seed);
    const tabu = new Int32Array(this.N);
    let step = 0, sinceBest = 0, restarts = 0;
    const violated = [];
    while (this.work < cap && this.repTotal > 0) {
      step++;
      violated.length = 0;
      for (let li = 0; li < this.lines.length; li++) if (this.repCost[li] > 0) violated.push(li);
      if (!violated.length) break;
      const li = violated[Math.floor(rnd() * violated.length)];
      const line = this.lines[li];
      const L = line.idx.length;
      this.repEnsure(li);
      let pickCell = -1, pickGain = Infinity;
      const cand = [];
      for (let i = 0; i < L; i++) {
        const cell = line.idx[i];
        if (this.repHard[cell] >= 0) continue;
        const perp = li < H ? this.cellCol[cell] : this.cellRow[cell];
        this.repEnsure(perp);
        const pos = li < H ? this.cellPosInCol[cell] : this.cellPosInRow[cell];
        const cur = this.repCur[cell];
        const dPerp = (cur ? this.repCostIf0[perp][pos] : this.repCostIf1[perp][pos]) - (cur ? this.repCostIf1[perp][pos] : this.repCostIf0[perp][pos]);
        const dLi = (cur ? this.repCostIf0[li][i] : this.repCostIf1[li][i]) - (cur ? this.repCostIf1[li][i] : this.repCostIf0[li][i]);
        let gain = dPerp + dLi - 1;
        gain -= (cur ? -1 : 1) * Math.max(-20, Math.min(20, this.belief[cell])) * 0.0005;
        cand.push(cell);
        if (tabu[cell] > step && this.repTotal + gain >= bestCost) continue;
        if (gain < pickGain) { pickGain = gain; pickCell = cell; }
      }
      if (!cand.length) break;
      if (pickCell < 0 || rnd() < 0.22) pickCell = cand[Math.floor(rnd() * cand.length)];
      this.repCur[pickCell] = this.repCur[pickCell] ? 0 : 1;
      this.repDirty[this.cellRow[pickCell]] = 1;
      this.repDirty[this.cellCol[pickCell]] = 1;
      tabu[pickCell] = step + 8 + Math.floor(rnd() * 12);
      this.repEnsureAll();
      if (this.repTotal < bestCost) {
        bestCost = this.repTotal;
        best.set(this.repCur);
        sinceBest = 0;
      } else sinceBest++;
      if (sinceBest > 2500) {
        restarts++;
        sinceBest = 0;
        if (restarts % 2 === 1) {
          this.repCur.set(best);
          const bad = [];
          this.repDirty.fill(1); this.repEnsureAll();
          for (let l2 = 0; l2 < this.lines.length; l2++) {
            if (this.repCost[l2] > 0) {
              const idx = this.lines[l2].idx;
              for (let i = 0; i < idx.length; i++) if (this.repHard[idx[i]] < 0) bad.push(idx[i]);
            }
          }
          const flips = Math.min(bad.length, 12 + Math.floor(rnd() * 25));
          for (let f = 0; f < flips && bad.length; f++) {
            const c = bad[Math.floor(rnd() * bad.length)];
            this.repCur[c] = this.repCur[c] ? 0 : 1;
          }
        } else {
          for (let i = 0; i < this.N; i++) {
            if (this.repHard[i] < 0) this.repCur[i] = (this.belief[i] + (rnd() * 2 - 1) * 6) >= 0 ? 1 : 0;
          }
        }
        this.repDirty.fill(1);
        this.repEnsureAll();
        if (this.repTotal < bestCost) { bestCost = this.repTotal; best.set(this.repCur); }
      }
    }
    if (bestCost === 0) {
      for (let i = 0; i < this.N; i++) {
        if (this.grid[i] === UNK) this.assign(i, best[i] ? FIL : EMP);
      }
      const st = this.propagate(budget);
      return st === 'ok' && this.unknowns === 0 && this.verify();
    }
    this.repairBest = best;
    for (let i = 0; i < this.N; i++) {
      if (this.grid[i] === UNK) this.belief[i] += best[i] ? 3 : -3;
    }
    return false;
  }

  // ---- DFS ----
  components() {
    const comp = this.comp;
    comp.fill(-1);
    const sizes = [];
    const stack = [];
    let cid = 0;
    for (let c = 0; c < this.N; c++) {
      if (this.grid[c] !== UNK || comp[c] !== -1) continue;
      let size = 0;
      stack.length = 0;
      stack.push(c); comp[c] = cid;
      this.lineSeenCur++;
      while (stack.length) {
        const cell = stack.pop();
        size++;
        for (const li of [this.cellRow[cell], this.cellCol[cell]]) {
          if (this.lineSeen[li] === this.lineSeenCur) continue;
          this.lineSeen[li] = this.lineSeenCur;
          const idx = this.lines[li].idx;
          for (let i = 0; i < idx.length; i++) {
            const o = idx[i];
            if (this.grid[o] === UNK && comp[o] === -1) { comp[o] = cid; stack.push(o); }
          }
        }
      }
      sizes.push(size);
      cid++;
    }
    this.compSize = sizes;
    return sizes;
  }

  verify() {
    const clueOf = (cells) => {
      const out = []; let run = 0;
      for (const v of cells) { if (v === FIL) run++; else if (run) { out.push(run); run = 0; } }
      if (run) out.push(run);
      return out;
    };
    const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
    for (const line of this.lines) {
      const cells = [...line.idx].map(i => this.grid[i]);
      if (!same(clueOf(cells), [...line.clue])) return false;
    }
    return true;
  }

  probePool(pool, budget, trialCap = 48) {
    let best = null;
    for (const cell of pool) {
      if (this.grid[cell] !== UNK) continue;
      if (this.work > budget) return { status: 'budget', best };
      this.probes++;
      let mark = this.trail.length;
      this.assign(cell, FIL);
      let st = this.propagate(budget, trialCap);
      const a1len = this.trail.length - mark;
      this.stampCur++;
      for (let i = mark; i < this.trail.length; i++) { const c = this.trail[i]; this.stamp[c] = this.stampCur; this.stampVal[c] = this.grid[c]; }
      const s1 = st;
      this.undo(mark);
      if (s1 === 'budget') return { status: 'budget', best };
      mark = this.trail.length;
      this.assign(cell, EMP);
      st = this.propagate(budget, trialCap);
      const a2len = this.trail.length - mark;
      const s2 = st;
      let commons = null;
      if (s1 !== 'contra' && s2 !== 'contra') {
        commons = [];
        for (let i = mark; i < this.trail.length; i++) {
          const c = this.trail[i];
          if (this.stamp[c] === this.stampCur && this.stampVal[c] === this.grid[c]) commons.push([c, this.grid[c]]);
        }
      }
      this.undo(mark);
      if (s2 === 'budget') return { status: 'budget', best };
      if (s1 === 'contra' && s2 === 'contra') return { status: 'contra', best };
      if (s1 === 'contra' || s2 === 'contra') {
        this.assign(cell, s1 === 'contra' ? EMP : FIL);
        this.reasonLine[cell] = -3;
        const st2 = this.propagate(budget);
        if (st2 !== 'ok') return { status: st2, best };
        return { status: 'moved', best };
      }
      if (commons && commons.length) {
        for (const [c, v] of commons) { this.assign(c, v); this.reasonLine[c] = -3; }
        const st2 = this.propagate(budget);
        if (st2 !== 'ok') return { status: st2, best };
        return { status: 'moved', best };
      }
      const impact = a1len * a2len;
      if (!best || impact > best.impact) best = { cell, impact, n1: a1len, n2: a2len };
    }
    return { status: 'stuck', best };
  }



  // ---- CDCL engine ----
  heapPush(c) {
    this.heapPos[c] = this.heap.length;
    this.heap.push(c);
    this.heapUp(this.heap.length - 1);
  }
  heapUp(i) {
    const h = this.heap, act = this.activity;
    const c = h[i];
    while (i > 0) {
      const p = (i - 1) >> 1;
      if (act[h[p]] >= act[c]) break;
      h[i] = h[p]; this.heapPos[h[i]] = i;
      i = p;
    }
    h[i] = c; this.heapPos[c] = i;
  }
  heapDown(i) {
    const h = this.heap, act = this.activity;
    const c = h[i];
    const n = h.length;
    while (true) {
      let l = i * 2 + 1, r = l + 1, m = i;
      if (l < n && act[h[l]] > act[c]) m = l;
      if (r < n && act[h[r]] > act[h[m]]) m = r;
      if (m === i) break;
      h[i] = h[m]; this.heapPos[h[i]] = i;
      i = m;
    }
    h[i] = c; this.heapPos[c] = i;
  }
  heapPopMax() {
    const h = this.heap;
    const top = h[0];
    const last = h.pop();
    this.heapPos[top] = -1;
    if (h.length) { h[0] = last; this.heapPos[last] = 0; this.heapDown(0); }
    return top;
  }
  bumpAct(c) {
    this.activity[c] += this.actInc;
    if (this.activity[c] > 1e100) {
      for (let i = 0; i < this.N; i++) this.activity[i] *= 1e-100;
      this.actInc *= 1e-100;
    }
    if (this.heapPos[c] >= 0) this.heapDirty = true;
  }
  heapify() {
    this.work += this.heap.length * 2;
    for (let i = (this.heap.length >> 1) - 1; i >= 0; i--) this.heapDown(i);
    this.heapDirty = false;
  }
  litTrue(lit) { return this.grid[lit >> 1] === (lit & 1 ? FIL : EMP); }
  litFalse(lit) { const g = this.grid[lit >> 1]; return g !== UNK && g !== (lit & 1 ? FIL : EMP); }

  propagateNogoods(budget) {
    while (this.ngTrailPtr < this.trail.length) {
      const cell = this.trail[this.ngTrailPtr++];
      const lit = cell * 2 + (this.grid[cell] === FIL ? 1 : 0);
      const wl = this.watch[lit];
      let i = 0;
      while (i < wl.length) {
        this.work += 6;
        if (this.work > budget) return 'budget';
        const ngIdx = wl[i];
        const ng = this.nogoods[ngIdx];
        if (ng.deleted) { wl[i] = wl[wl.length - 1]; wl.pop(); continue; }
        const lits = ng.lits;
        if (lits[0] === lit) { lits[0] = lits[1]; lits[1] = lit; }
        const other = lits[0];
        if (this.litFalse(other)) { i++; continue; }
        let moved = false;
        for (let k = 2; k < lits.length; k++) {
          this.work += 2;
          if (!this.litTrue(lits[k])) {
            const t = lits[1]; lits[1] = lits[k]; lits[k] = t;
            this.watch[lits[1]].push(ngIdx);
            wl[i] = wl[wl.length - 1]; wl.pop();
            moved = true;
            break;
          }
        }
        if (moved) continue;
        if (!this.litTrue(other)) {
          const oc = other >> 1;
          this.assign(oc, other & 1 ? EMP : FIL);
          this.reasonLine[oc] = -4;
          this.reasonNg[oc] = ngIdx;
          i++;
          continue;
        }
        this.conflictKind = 'nogood';
        this.conflictNogood = ngIdx;
        return 'contra';
      }
    }
    return 'ok';
  }

  cdclPropagate(budget) {
    if (this._pendingContra) return 'contra';
    while (true) {
      const st = this.propagate(budget);
      if (st !== 'ok') { if (st === 'contra') { this.conflictKind = 'line'; this._pendingContra = true; } return st; }
      const before = this.trail.length;
      const st2 = this.propagateNogoods(budget);
      if (st2 !== 'ok') { if (st2 === 'contra') this._pendingContra = true; return st2; }
      if (this.trail.length === before) return 'ok';
    }
  }

  // Minimal-ish support for a line-implied cell: greedily drop slice cells
  // whose removal still forces the cell (checked with bitsetSolve). Sound:
  // the kept subset still implies the cell by construction.
  lineSupport(cell, li, slice) {
    const line = this.lines[li];
    const L = line.idx.length, k = line.clue.length;
    const posOf = (c) => (li < this.H ? this.cellPosInRow[c] : this.cellPosInCol[c]);
    const cp = posOf(cell);
    let f0 = 0, f1 = 0, f2 = 0, e0 = 0, e1 = 0, e2 = 0;
    const setBit = (c, on) => {
      const p = posOf(c), w = p >> 5, b = 1 << (p & 31);
      if (this.grid[c] === FIL) { if (w === 0) f0 = on ? f0 | b : f0 & ~b; else if (w === 1) f1 = on ? f1 | b : f1 & ~b; else f2 = on ? f2 | b : f2 & ~b; }
      else { if (w === 0) e0 = on ? e0 | b : e0 & ~b; else if (w === 1) e1 = on ? e1 | b : e1 & ~b; else e2 = on ? e2 | b : e2 & ~b; }
    };
    for (const c of slice) setBit(c, true);
    const order = [...slice].sort((a, b) => Math.abs(posOf(b) - cp) - Math.abs(posOf(a) - cp));
    const removed = new Set();
    const cw = cp >> 5, cb = 1 << (cp & 31);
    let trials = 0;
    for (const c of order) {
      if (trials >= 14) break;
      trials++;
      setBit(c, false);
      const ok = this.bitsetSolve(L, line.clue, f0, f1, f2, e0, e1, e2);
      let forced = 0;
      if (ok) {
        const f = ((cw === 0 ? this.curF0 : cw === 1 ? this.curF1 : this.curF2) & cb) !== 0;
        const e = ((cw === 0 ? this.curE0 : cw === 1 ? this.curE1 : this.curE2) & cb) !== 0;
        forced = f && !e ? FIL : e && !f ? EMP : 0;
      }
      if (forced === this.grid[cell]) removed.add(c);
      else setBit(c, true);
    }
    this.work += trials * (((L + 1) * (k + 1) >> 2) + 40);
    return slice.filter((c) => !removed.has(c));
  }

  antecedents(cell, out) {
    out.length = 0;
    const r = this.reasonLine[cell];
    if (r >= 0) {
      const list = r < this.H ? this.rowAssigned[r] : this.colAssigned[r - this.H];
      const pos = r < this.H ? this.rowListPos[cell] : this.colListPos[cell];
      const slice = list.slice(0, pos);
      if (slice.length > 16 && this.supportShrink === true) {
        if (!this._supCache) this._supCache = new Map();
        const key = cell + '|' + slice.join(',');
        const hit = this._supCache.get(key);
        if (hit) { for (const c of hit) out.push(c); return out; }
        const ants = this.lineSupport(cell, r, slice);
        this._supCache.set(key, ants);
        for (const c of ants) out.push(c);
        return out;
      }
      for (const c of slice) out.push(c);
    } else if (r === -4) {
      const lits = this.nogoods[this.reasonNg[cell]].lits;
      for (let i = 0; i < lits.length; i++) {
        const c = lits[i] >> 1;
        if (c !== cell) out.push(c);
      }
    }
    return out;
  }

  antecedentsCached(cell) {
    let a = this._antCache.get(cell);
    if (!a) {
      const tmp = [];
      this.antecedents(cell, tmp);
      a = Int32Array.from(tmp);
      this._antCache.set(cell, a);
    }
    return a;
  }

  minimizeLearnt(learnt) {
    if (learnt.length <= 2 || learnt.length > 320) return learnt;
    const inSet = new Set();
    let learntMask = 0;
    for (const lit of learnt) {
      inSet.add(lit >> 1);
      learntMask |= 1 << (this.levelOf[lit >> 1] & 31);
    }
    const memo = new Map();
    let visits = 0;
    const redundant = (cell) => {
      if (memo.has(cell)) return memo.get(cell);
      if (++visits > 24000) return false;
      const ants = this.antecedentsCached(cell);
      this.work += 20 + ants.length * 4;
      if (!ants.length) { memo.set(cell, false); return false; }
      memo.set(cell, true); // tentative (cycle guard; reason graph is a DAG by assignPos)
      for (const a of ants) {
        if (this.levelOf[a] === 0 || inSet.has(a)) continue;
        if (((1 << (this.levelOf[a] & 31)) & ~learntMask) !== 0) { memo.set(cell, false); return false; }
        if (!redundant(a)) { memo.set(cell, false); return false; }
      }
      return true;
    };
    const out = [learnt[0]];
    for (let i = 1; i < learnt.length; i++) {
      const cell = learnt[i] >> 1;
      if (!redundant(cell)) out.push(learnt[i]);
    }
    return out;
  }

  analyze() {
    this._antCache = new Map();
    const learnt = [];
    let pathC = 0;
    this.confCur++;
    const cur = this.confCur;
    const seen = this.confStamp;
    const initCells = [];
    if (this.conflictKind === 'line') {
      for (const c of this.lines[this.conflictLine].idx) if (this.grid[c] !== UNK) initCells.push(c);
    } else {
      const lits = this.nogoods[this.conflictNogood].lits;
      for (let i = 0; i < lits.length; i++) initCells.push(lits[i] >> 1);
      this.nogoods[this.conflictNogood].act += 1;
      this.updateLbd(this.conflictNogood);
    }
    for (const c of initCells) {
      this.bumpAct(c);
      this.work += 4;
      if (seen[c] === cur) continue;
      seen[c] = cur;
      if (this.levelOf[c] === this.curLevel) pathC++;
      else if (this.levelOf[c] > 0) learnt.push(c * 2 + (this.grid[c] === FIL ? 1 : 0));
    }
    // Effective analysis level: normally curLevel. If the conflict was already
    // implied before the newest decision levels (no init cell at curLevel),
    // analyze at the highest level present among init cells instead.
    let effLevel = this.curLevel;
    if (pathC === 0) {
      let m = 0;
      for (const c of initCells) if (this.levelOf[c] > m) m = this.levelOf[c];
      if (m === 0) return { contra: true };
      effLevel = m;
      learnt.length = 0;
      for (const c of initCells) {
        if (this.levelOf[c] === effLevel) pathC++;
        else if (this.levelOf[c] > 0) learnt.push(c * 2 + (this.grid[c] === FIL ? 1 : 0));
      }
    }
    let idx = this.trail.length - 1;
    let uipCell = -1;
    const ants = [];
    while (true) {
      while (idx >= 0 && seen[this.trail[idx]] !== cur) idx--;
      if (idx < 0) return { restart: true }; // last-resort guard; should not happen
      const cell = this.trail[idx--];
      pathC--;
      if (pathC === 0) { uipCell = cell; break; }
      const ants = this.antecedentsCached(cell);
      this.work += 30 + ants.length * 8;
      if (this.reasonLine[cell] === -4) { this.nogoods[this.reasonNg[cell]].act += 1; this.updateLbd(this.reasonNg[cell]); }
      for (const a of ants) {
        this.bumpAct(a);
        this.work += 4;
        if (this.levelOf[a] === 0 || seen[a] === cur) continue;
        seen[a] = cur;
        if (this.levelOf[a] === effLevel) pathC++;
        else learnt.push(a * 2 + (this.grid[a] === FIL ? 1 : 0));
      }
    }
    learnt.unshift(uipCell * 2 + (this.grid[uipCell] === FIL ? 1 : 0));
    const minimized = this.minimizeLearnt(learnt);
    let bj = 0;
    const lvSeen = new Set();
    for (let i = 0; i < minimized.length; i++) {
      const lv = this.levelOf[minimized[i] >> 1];
      lvSeen.add(lv);
      if (i > 0 && lv > bj) bj = lv;
    }
    this.actInc *= 1.0526315789473684; // 1/0.95
    return { lits: minimized, uipCell, backjumpLevel: bj, lbd: lvSeen.size };
  }

  updateLbd(ngIdx) {
    const ng = this.nogoods[ngIdx];
    const lits = ng.lits;
    this.work += lits.length * 6;
    let lbd = 0;
    const seenLv = [];
    for (let i = 0; i < lits.length; i++) {
      const lv = this.levelOf[lits[i] >> 1];
      if (!seenLv.includes(lv)) { seenLv.push(lv); lbd++; }
    }
    ng.lbd = lbd;
  }

  addNogood(lits, lbd = 99) {
    const idx = this.nogoods.length;
    const arr = Int32Array.from(lits);
    this.nogoods.push({ lits: arr, act: 0, lbd, deleted: false });
    if (arr.length > 1) {
      let mi = 1;
      for (let i = 2; i < arr.length; i++) if (this.levelOf[arr[i] >> 1] > this.levelOf[arr[mi] >> 1]) mi = i;
      const t = arr[1]; arr[1] = arr[mi]; arr[mi] = t;
      this.watch[arr[0]].push(idx);
      this.watch[arr[1]].push(idx);
    }
    return idx;
  }

  reduceNogoods() {
    const alive = [];
    for (let i = 0; i < this.nogoods.length; i++) if (!this.nogoods[i].deleted) alive.push(i);
    if (alive.length < 12000) return;
    // keep lbd<=2 always; delete worst (high lbd, low activity) down to 8000
    alive.sort((a, b) => {
      const na = this.nogoods[a], nb = this.nogoods[b];
      if (na.lbd !== nb.lbd) return na.lbd - nb.lbd;
      return nb.act - na.act;
    });
    let keep = 0;
    for (const i of alive) {
      const ng = this.nogoods[i];
      if (ng.lbd <= 2 || ng.lits.length <= 2 || keep < 8000) { keep++; continue; }
      ng.deleted = true;
    }
    // rebuild watch lists from alive nogoods
    this.watch = Array.from({ length: 2 * this.N }, () => []);
    for (let i = 0; i < this.nogoods.length; i++) {
      const ng = this.nogoods[i];
      if (ng.deleted || ng.lits.length <= 1) continue;
      this.watch[ng.lits[0]].push(i);
      this.watch[ng.lits[1]].push(i);
    }
  }

  luby(i) {
    // Luby sequence
    let k = 1;
    while ((1 << k) - 1 < i + 1) k++;
    if (i + 1 === (1 << k) - 1) return 1 << (k - 1);
    return this.luby(i - ((1 << (k - 1)) - 1));
  }

  // Root probing: failed-literal + common-implication fixing at level 0 (all sound).
  // Candidates are unknown cells in low-placement lines. Returns 'solved'|'contra'|'ok'|'budget'.
  snapshotRootFacts(fromMark) {
    if (!this.rootFacts) this.rootFacts = new Map();
    for (let i = fromMark; i < this.trail.length; i++) {
      const c = this.trail[i];
      this.rootFacts.set(c, this.grid[c]);
    }
  }

  probeRoot(cap) {
    const mark0 = this.trail.length;
    const done = (r) => { if (r !== 'contra') this.snapshotRootFacts(mark0); return r; };
    this.refreshCounts();
    let progressed = true;
    while (progressed) {
      if (this.work > cap) return done('budget');
      if (this.unknowns === 0) return done(this.verify() ? 'solved' : 'contra');
      progressed = false;
      this.work += this.N * 3;
      const cand = [];
      for (let c = 0; c < this.N; c++) {
        if (this.grid[c] !== UNK) continue;
        const s2 = Math.min(this.lineTotal[this.cellRow[c]], this.lineTotal[this.cellCol[c]]);
        cand.push([s2, -Math.abs(this.belief[c]), c]);
      }
      cand.sort((x, y) => x[0] - y[0] || x[1] - y[1] || x[2] - y[2]);
      const poolSet = new Set(cand.slice(0, 40).map((x) => x[2]));
      const byBelief = [...cand].sort((x, y) => x[1] - y[1] || x[2] - y[2]).slice(0, 40);
      for (const x of byBelief) poolSet.add(x[2]);
      const pool = cand.filter((x) => poolSet.has(x[2]));
      let tried = 0;
      for (const [s2, , cell] of pool) {
        if (tried >= 80) break;
        if (this.grid[cell] !== UNK) continue;
        if (this.work > cap) return done('budget');
        tried++;
        this.probes++;
        let mark = this.trail.length;
        this.assign(cell, FIL);
        let st = this.propagate(cap);
        if (st === 'budget') { this.undo(mark); return done('budget'); }
        this.stampCur++;
        for (let i = mark; i < this.trail.length; i++) { const c = this.trail[i]; this.stamp[c] = this.stampCur; this.stampVal[c] = this.grid[c]; }
        const s1 = st;
        this.undo(mark);
        if (s1 === 'contra') {
          this.assign(cell, EMP);
          st = this.propagate(cap);
          if (st === 'contra') return done('contra');
          if (st === 'budget') return done('budget');
          progressed = true;
          continue;
        }
        mark = this.trail.length;
        this.assign(cell, EMP);
        st = this.propagate(cap);
        if (st === 'budget') { this.undo(mark); return done('budget'); }
        if (st === 'contra') {
          this.undo(mark);
          this.assign(cell, FIL);
          st = this.propagate(cap);
          if (st === 'contra') return done('contra');
          if (st === 'budget') return done('budget');
          progressed = true;
          continue;
        }
        const commons = [];
        for (let i = mark; i < this.trail.length; i++) {
          const c = this.trail[i];
          if (this.stamp[c] === this.stampCur && this.stampVal[c] === this.grid[c]) commons.push([c, this.grid[c]]);
        }
        this.undo(mark);
        if (commons.length) {
          for (const [c, v] of commons) if (this.grid[c] === UNK) this.assign(c, v);
          st = this.propagate(cap);
          if (st === 'contra') return done('contra');
          if (st === 'budget') return done('budget');
          progressed = true;
        }
      }
      if (progressed) this.refreshCounts();
    }
    return done(this.unknowns === 0 ? (this.verify() ? 'solved' : 'contra') : 'ok');
  }

  // Probing under active nogoods at level 0 (CDCL restarts): failed literals and
  // common implications become level-0 fixes. Returns 'ok'|'contra'|'budget'.
  probeCdcl(cap) {
    const mark0 = this.trail.length;
    const done = (r) => { if (r !== 'contra') this.snapshotRootFacts(mark0); return r; };
    this.refreshCounts();
    let progressed = true;
    let passes = 0;
    while (progressed && passes < 2) {
      passes++;
      progressed = false;
      if (this.work > cap) return done('budget');
      this.work += this.N * 3;
      const cand = [];
      for (let c = 0; c < this.N; c++) {
        if (this.grid[c] !== UNK) continue;
        const s2 = Math.min(this.lineTotal[this.cellRow[c]], this.lineTotal[this.cellCol[c]]);
        cand.push([s2, -this.activity[c], c]);
      }
      cand.sort((x, y) => x[0] - y[0] || x[1] - y[1] || x[2] - y[2]);
      const poolSet = new Set(cand.slice(0, 24).map((x) => x[2]));
      const byAct = [...cand].sort((x, y) => x[1] - y[1] || x[2] - y[2]).slice(0, 24);
      for (const x of byAct) poolSet.add(x[2]);
      const pool = cand.filter((x) => poolSet.has(x[2]));
      let tried = 0;
      for (const [, , cell] of pool) {
        if (tried >= 48) break;
        if (this.grid[cell] !== UNK) continue;
        if (this.work > cap) return done('budget');
        tried++;
        this.probes++;
        let mark = this.trail.length;
        this.assign(cell, FIL);
        let st = this.cdclPropagate(cap);
        if (st === 'budget') { this.undo(mark); this.ngTrailPtr = this.trail.length; return done('budget'); }
        this.stampCur++;
        for (let i = mark; i < this.trail.length; i++) { const c = this.trail[i]; this.stamp[c] = this.stampCur; this.stampVal[c] = this.grid[c]; }
        const s1 = st;
        this.undo(mark);
        this.ngTrailPtr = this.trail.length;
        if (s1 === 'contra') {
          this.assign(cell, EMP);
          st = this.cdclPropagate(cap);
          if (st === 'contra') return done('contra');
          if (st === 'budget') return done('budget');
          progressed = true;
          continue;
        }
        mark = this.trail.length;
        this.assign(cell, EMP);
        st = this.cdclPropagate(cap);
        if (st === 'budget') { this.undo(mark); this.ngTrailPtr = this.trail.length; return done('budget'); }
        if (st === 'contra') {
          this.undo(mark);
          this.ngTrailPtr = this.trail.length;
          this.assign(cell, FIL);
          st = this.cdclPropagate(cap);
          if (st === 'contra') return done('contra');
          if (st === 'budget') return done('budget');
          progressed = true;
          continue;
        }
        const commons = [];
        for (let i = mark; i < this.trail.length; i++) {
          const c = this.trail[i];
          if (this.stamp[c] === this.stampCur && this.stampVal[c] === this.grid[c]) commons.push([c, this.grid[c]]);
        }
        this.undo(mark);
        this.ngTrailPtr = this.trail.length;
        if (commons.length) {
          for (const [c, v] of commons) if (this.grid[c] === UNK) this.assign(c, v);
          st = this.cdclPropagate(cap);
          if (st === 'contra') return done('contra');
          if (st === 'budget') return done('budget');
          progressed = true;
        }
      }
      if (progressed) this.refreshCounts();
    }
    return done('ok');
  }

  cdclSolve(budget, seed = 1) {
    // assumes grid reset + initial propagate done by caller; belief set for phases
    this.cdclActive = true;
    // Nogoods are globally valid: persist them across CDCL attempts on this
    // puzzle so learning accumulates instead of restarting from scratch.
    if (this.nogoodsPersist && this.nogoodsPersist.length) {
      this.nogoods = this.nogoodsPersist.filter((ng) => !ng.deleted);
      this.watch = Array.from({ length: 2 * this.N }, () => []);
      for (let i = 0; i < this.nogoods.length; i++) {
        const lits = this.nogoods[i].lits;
        if (lits.length > 1) { this.watch[lits[0]].push(i); this.watch[lits[1]].push(i); }
      }
      this.work += this.nogoods.length * 20;
    } else {
      this.nogoods = [];
      this.watch = Array.from({ length: 2 * this.N }, () => []);
    }
    this.ngTrailPtr = 0;
    this.actInc = 1;
    const rnd = mulberry32(seed * 17 + 3);
    for (let i = 0; i < this.N; i++) {
      const keepAct = this.activity[i] > 0 && this.nogoods.length ? this.activity[i] : 0;
      this.activity[i] = keepAct + Math.abs(this.belief[i]) * 10 + rnd() * 0.01;
      this.phase[i] = this.belief[i] >= 0 ? FIL : EMP;
      this.heapPos[i] = -1;
    }
    this.targetPhase = new Int8Array(this.N);
    let bestTrail = 0;
    let conflictsAtBest = 0;
    this.heap.length = 0;
    for (let i = 0; i < this.N; i++) if (this.grid[i] === UNK) this.heapPush(i);
    this.curLevel = 0;
    const levelMark = [this.trail.length];
    let conflicts = 0, restartIdx = 0, conflictsAtRestart = 0;
    let emaFast = 0, emaSlow = 0;
    let needBurst = true;
    let result = 'budget';
    while (true) {
      const st = this.cdclPropagate(budget);
      if (st === 'budget') { result = 'budget'; break; }
      if (st === 'contra') {
        if (this.curLevel === 0) { result = 'contra'; break; }
        conflicts++;
        this.cdclConflicts = conflicts;
        const an = this.analyze();
        if (an.contra) { result = 'contra'; break; }
        if (an.restart) {
          restartIdx++;
          conflictsAtRestart = conflicts;
          this.undo(levelMark[0]);
          this.curLevel = 0;
          levelMark.length = 1;
          this.ngTrailPtr = 0;
          needBurst = true;
          continue;
        }
        const ngIdx = this.addNogood(an.lits, an.lbd);
        emaFast += (an.lbd - emaFast) / 32;
        emaSlow += (an.lbd - emaSlow) / 4096;
        // backjump
        this.undo(levelMark[an.backjumpLevel + 1]);
        this.curLevel = an.backjumpLevel;
        levelMark.length = an.backjumpLevel + 1;
        this.ngTrailPtr = this.trail.length;
        const uipLit = an.lits[0];
        this.assign(an.uipCell, uipLit & 1 ? EMP : FIL);
        this.reasonLine[an.uipCell] = -4;
        this.reasonNg[an.uipCell] = ngIdx;
        if (conflicts % 2000 === 0) this.reduceNogoods();
        const sinceRestart = conflicts - conflictsAtRestart;
        if ((sinceRestart >= 120 && emaFast > emaSlow * 1.08) || sinceRestart >= this.luby(restartIdx) * 500) {
          restartIdx++;
          conflictsAtRestart = conflicts;
          this.undo(levelMark[0]);
          this.curLevel = 0;
          levelMark.length = 1;
          this.ngTrailPtr = 0; // reprocess root assignments so unit nogoods re-assert
          needBurst = true;
          {
            const pr = this.probeCdcl(this.work + (budget - this.work) * 0.02);
            if (pr === 'contra') { result = 'contra'; break; }
            if (pr === 'budget') { result = 'budget'; break; }
            levelMark[0] = this.trail.length;
          }
        }
        continue;
      }
      if (this.unknowns === 0) { result = this.verify() ? 'solved' : 'contra'; break; }
      if (needBurst) {
        needBurst = false;
        this.runBP(8, 0.6, budget);
        if (this.work > budget) { result = 'budget'; break; }
        const burst = [];
        for (let i = 0; i < this.N; i++) {
          if (this.grid[i] !== UNK) continue;
          const b = Math.abs(this.belief[i]);
          this.phase[i] = this.belief[i] >= 0 ? FIL : EMP;
          this.activity[i] += this.actInc * Math.min(10, b) * 0.3;
          if (b >= 4) burst.push([b, i]);
        }
        this.heapDirty = true;
        burst.sort((x, y) => y[0] - x[0] || x[1] - y[1]);
        let burstContra = false;
        let burstBudget = false;
        for (const [, bc] of burst.slice(0, 32)) {
          if (this.grid[bc] !== UNK) continue;
          this.curLevel++;
          levelMark[this.curLevel] = this.trail.length;
          this.assign(bc, this.belief[bc] >= 0 ? FIL : EMP);
          const bst = this.cdclPropagate(budget);
          if (bst === 'budget') { burstBudget = true; break; }
          if (bst === 'contra') { burstContra = true; break; }
          if (this.unknowns === 0) break;
        }
        if (burstBudget) { result = 'budget'; break; }
        if (burstContra) continue;
        if (this.unknowns === 0) { result = this.verify() ? 'solved' : 'contra'; break; }
      }
      if (this.trail.length > bestTrail) {
        bestTrail = this.trail.length;
        conflictsAtBest = conflicts;
        for (const c of this.trail) this.targetPhase[c] = this.grid[c];
      }
      if (this.heapDirty) this.heapify();
      let cell = -1;
      while (this.heap.length) {
        const c = this.heapPopMax();
        if (this.grid[c] === UNK) { cell = c; break; }
      }
      if (cell < 0) { result = this.verify() ? 'solved' : 'contra'; break; }
      // placement branching: branch on the better line through the top-activity cell
      let branched = false;
      {
        const r = this.cellRow[cell], c2 = this.cellCol[cell];
        if (this.countDirty[r]) { this.lineTotal[r] = this.countPlacements(r); this.countDirty[r] = 0; }
        if (this.countDirty[c2]) { this.lineTotal[c2] = this.countPlacements(c2); this.countDirty[c2] = 0; }
        const li = this.lineTotal[r] <= this.lineTotal[c2] ? r : c2;
        const lt = this.lineTotal[li];
        if (lt > 1 && lt <= 64) {
          const pls = this.placements(li, 64);
          if (pls && pls.length > 1) {
            const line = this.lines[li];
            this.work += pls.length * line.idx.length * 0.5;
            let bestPl = null, bestSc = -Infinity;
            for (const pl of pls) {
              let sc = 0;
              for (let i = 0; i < pl.length; i++) {
                const cc = line.idx[i];
                if (this.grid[cc] !== UNK) continue;
                sc += pl[i] === FIL ? this.belief[cc] : -this.belief[cc];
                if (this.targetPhase[cc] === pl[i]) sc += 0.75;
              }
              if (sc > bestSc) { bestSc = sc; bestPl = pl; }
            }
            for (let i = 0; i < bestPl.length; i++) {
              const cc = line.idx[i];
              if (this.grid[cc] !== UNK) continue;
              this.curLevel++;
              levelMark[this.curLevel] = this.trail.length;
              this.assign(cc, bestPl[i]);
              branched = true;
              const pst = this.cdclPropagate(budget);
              if (pst !== 'ok') break;
              if (this.unknowns === 0) break;
            }
          }
        }
      }
      if (!branched) {
        this.curLevel++;
        levelMark[this.curLevel] = this.trail.length;
        this.assign(cell, this.targetPhase[cell] || this.phase[cell] || FIL);
      }
    }
    if (result !== 'contra') {
      if (!this.rootFacts) this.rootFacts = new Map();
      for (const c of this.trail) if (this.levelOf[c] === 0) this.rootFacts.set(c, this.grid[c]);
      this.nogoodsPersist = this.nogoods;
    }
    this.cdclActive = false;
    this.curLevel = 0;
    return result;
  }

  // Conflict analysis: set of decimation-stack indices whose decisions (with propagation)
  // imply the current contradiction (this.conflictLine). Over-approximate supersets are sound.
  conflictDecisions(stack, excludeCell = -1) {
    const out = new Set();
    if (this.conflictLine < 0) return out;
    this.confCur++;
    const cur = this.confCur;
    const queue = [];
    const push = (c) => { if (c !== excludeCell && this.confStamp[c] !== cur) { this.confStamp[c] = cur; queue.push(c); } };
    for (const c of this.lines[this.conflictLine].idx) if (this.grid[c] !== UNK) push(c);
    while (queue.length) {
      const c = queue.pop();
      const di = this.decisionOf[c];
      if (di >= 0) { out.add(di); continue; }
      const r = this.reasonLine[c];
      if (r >= 0) {
        for (const c2 of this.lines[r].idx) {
          if (this.grid[c2] !== UNK && this.assignPos[c2] < this.assignPos[c]) push(c2);
        }
      } else {
        // -3 (implied by prefix) or stray decision: all earlier stack decisions (superset)
        for (let i = 0; i < stack.length; i++) {
          if (this.assignPos[stack[i].cell] < this.assignPos[c]) out.add(i);
        }
      }
    }
    return out;
  }

  // CBJ backjump: flip deepest decision in conflictSet, merging conflict sets of popped entries.
  // Returns 'ok' | 'exhausted' | 'budget'.
  decimateBackjump(stack, conflictSet, cap) {
    while (true) {
      let target = -1;
      for (const i of conflictSet) if (i < stack.length && i > target) target = i;
      if (target < 0) return 'exhausted';
      while (stack.length - 1 > target) {
        const e = stack.pop();
        this.decisionOf[e.cell] = -1;
        for (const x of e.conflict) if (x < stack.length) conflictSet.add(x);
      }
      const entry = stack[target];
      this.undo(entry.mark);
      if (entry.flipped) {
        for (const x of entry.conflict) if (x < target) conflictSet.add(x);
        conflictSet.delete(target);
        stack.pop();
        this.decisionOf[entry.cell] = -1;
        continue;
      }
      entry.flipped = true;
      const merged = new Set(entry.conflict);
      for (const x of conflictSet) if (x < target) merged.add(x);
      entry.conflict = merged;
      entry.pref = entry.pref === FIL ? EMP : FIL;
      entry.mark = this.trail.length;
      this.assign(entry.cell, entry.pref);
      const st = this.propagate(cap);
      if (st === 'budget') return 'budget';
      if (st === 'ok') return 'ok';
      conflictSet = this.conflictDecisions(stack);
    }
  }

  // BP-guided decimation search with CBJ: run BP, fix most confident cells one by one
  // (propagate after each); contradictions trigger conflict-directed backjumps over the
  // decision stack. Threshold lowers progressively; at low threshold, probing finds forced
  // moves / branch cells. Hands off to DFS when unknowns <= 500.
  // Returns 'solved'|'ok'|'contra'|'budget'. Stack persists across calls within a round.
  decimateLoop(budget, damping, reinf, stack) {
    const cap = Math.min(budget, this.work + (budget - this.work) * 0.5);
    this._decMinUnk = this.unknowns;
    this._decWorkAtMin = this.work;
    let thresh = 18;
    let needBP = true;
    const decide = (cell, pref) => {
      // returns 'ok'|'budget'|'backjumped'|'exhausted'
      const mark = this.trail.length;
      this.assign(cell, pref);
      let st = this.propagate(cap);
      if (st === 'budget') return 'budget';
      if (st === 'ok') {
        this.decisionOf[cell] = stack.length;
        stack.push({ cell, pref, mark, flipped: false, conflict: new Set() });
        return 'ok';
      }
      const D1 = this.conflictDecisions(stack, cell);
      this.undo(mark);
      const anti = pref === FIL ? EMP : FIL;
      const mark2 = this.trail.length;
      this.assign(cell, anti);
      st = this.propagate(cap);
      if (st === 'budget') return 'budget';
      if (st === 'ok') {
        this.decisionOf[cell] = stack.length;
        stack.push({ cell, pref: anti, mark: mark2, flipped: true, conflict: D1 });
        return 'ok';
      }
      const D2 = this.conflictDecisions(stack, cell);
      this.undo(mark2);
      for (const x of D2) D1.add(x);
      const bt = this.decimateBackjump(stack, D1, cap);
      return bt === 'ok' ? 'backjumped' : bt;
    };
    while (true) {
      if (this.work > cap) return 'budget';
      if (this.unknowns === 0) return this.verify() ? 'solved' : 'contra';
      if (this.unknowns <= 500) return 'ok';
      if (needBP || this.unknowns < this.bpUnknownsAtLast * 0.95) {
        this.runBP(5, damping, cap, reinf);
        needBP = false;
        if (this.work > cap) return 'budget';
      }
      const cells = [];
      for (let c = 0; c < this.N; c++) {
        if (this.grid[c] !== UNK) continue;
        const b = Math.abs(this.belief[c]);
        if (b >= thresh) cells.push([b, c]);
      }
      if (!cells.length) {
        if (thresh > 3) { thresh = Math.max(3, thresh * 0.55); needBP = true; continue; }
        // probing phase
        const pr = this.decimateProbe(cap, stack, decide);
        if (pr === 'budget' || pr === 'exhausted') return pr === 'budget' ? 'budget' : 'contra';
        if (pr === 'moved' || pr === 'backjumped') { needBP = true; continue; }
        // stuck: branch on probe's best cell
        if (pr && pr.cell !== undefined) {
          const r = decide(pr.cell, this.belief[pr.cell] >= 0 ? FIL : EMP);
          if (r === 'budget') return 'budget';
          if (r === 'exhausted') return 'contra';
          needBP = true;
          continue;
        }
        return 'ok';
      }
      cells.sort((x, y) => y[0] - x[0] || x[1] - y[1]);
      if (this.probeDecide) {
        // Probe-guided decision: trial the top candidates on both values with
        // capped propagation; pick the (cell, value) with the best combined
        // propagation gain and belief agreement. Contra sides force the other.
        const cands = cells.slice(0, 4).map((x) => x[1]);
        let bestPick = null;
        let moved = false;
        for (const c of cands) {
          if (this.grid[c] !== UNK) continue;
          if (this.work > cap) return 'budget';
          this.probes++;
          let mark = this.trail.length;
          this.assign(c, FIL);
          let st = this.propagate(cap, 48);
          const g1 = this.trail.length - mark;
          const s1 = st;
          this.undo(mark);
          if (s1 === 'budget') return 'budget';
          mark = this.trail.length;
          this.assign(c, EMP);
          st = this.propagate(cap, 48);
          const g2 = this.trail.length - mark;
          const s2 = st;
          this.undo(mark);
          if (s2 === 'budget') return 'budget';
          if (s1 === 'contra' || s2 === 'contra') {
            const r = decide(c, s1 === 'contra' ? EMP : FIL);
            if (r === 'budget') return 'budget';
            if (r === 'exhausted') return 'contra';
            moved = true;
            break;
          }
          const bel = this.belief[c];
          const sc1 = g1 + bel * 2 + Math.min(g1, g2) * 0.5;
          const sc2 = g2 - bel * 2 + Math.min(g1, g2) * 0.5;
          const pick = sc1 >= sc2 ? { cell: c, val: FIL, sc: sc1 } : { cell: c, val: EMP, sc: sc2 };
          if (!bestPick || pick.sc > bestPick.sc) bestPick = pick;
        }
        if (moved) continue;
        if (bestPick) {
          const r = decide(bestPick.cell, bestPick.val);
          if (r === 'budget') return 'budget';
          if (r === 'exhausted') return 'contra';
          if (r === 'backjumped') needBP = true;
          continue;
        }
        needBP = true;
        continue;
      }
      const batch = cells.slice(0, 6).map(x => x[1]);
      for (const c of batch) {
        if (this.grid[c] !== UNK) continue;
        if (this.work > cap) return 'budget';
        const r = decide(c, this.belief[c] >= 0 ? FIL : EMP);
        if (r === 'budget') return 'budget';
        if (r === 'exhausted') return 'contra';
        if (r === 'backjumped') { needBP = true; break; }
      }
    }
  }

  // Probing for decimateLoop: full-propagation trials on low-lineTotal cells.
  // Returns 'moved'|'backjumped'|'budget'|'exhausted'|{cell} (best branch cell).
  decimateProbe(cap, stack, decide) {
    this.refreshCounts();
    const sizes = this.components();
    let focusComp = 0;
    for (let i = 1; i < sizes.length; i++) if (sizes[i] < sizes[focusComp]) focusComp = i;
    const pool = [];
    for (let c = 0; c < this.N; c++) {
      if (this.comp[c] !== focusComp) continue;
      const s2 = Math.min(this.lineTotal[this.cellRow[c]], this.lineTotal[this.cellCol[c]]);
      pool.push([s2, c]);
    }
    pool.sort((x, y) => x[0] - y[0] || x[1] - y[1]);
    const poolCells = pool.slice(0, 32).map(x => x[1]);
    let best = null;
    for (const cell of poolCells) {
      if (this.grid[cell] !== UNK) continue;
      if (this.work > cap) return 'budget';
      this.probes++;
      let mark = this.trail.length;
      this.assign(cell, FIL);
      let st = this.propagate(cap);
      const a1 = this.trail.length - mark;
      const D1 = st === 'contra' ? this.conflictDecisions(stack, cell) : null;
      this.stampCur++;
      for (let i = mark; i < this.trail.length; i++) { const c = this.trail[i]; this.stamp[c] = this.stampCur; this.stampVal[c] = this.grid[c]; }
      const s1 = st;
      this.undo(mark);
      if (s1 === 'budget') return 'budget';
      mark = this.trail.length;
      this.assign(cell, EMP);
      st = this.propagate(cap);
      const a2 = this.trail.length - mark;
      const D2 = st === 'contra' ? this.conflictDecisions(stack, cell) : null;
      const s2 = st;
      let commons = null;
      if (s1 !== 'contra' && s2 !== 'contra') {
        commons = [];
        for (let i = mark; i < this.trail.length; i++) {
          const c = this.trail[i];
          if (this.stamp[c] === this.stampCur && this.stampVal[c] === this.grid[c]) commons.push([c, this.grid[c]]);
        }
      }
      this.undo(mark);
      if (s2 === 'budget') return 'budget';
      if (s1 === 'contra' && s2 === 'contra') {
        for (const x of D2) D1.add(x);
        const bt = this.decimateBackjump(stack, D1, cap);
        return bt === 'ok' ? 'backjumped' : bt;
      }
      if (s1 === 'contra' || s2 === 'contra') {
        const r = decide(cell, s1 === 'contra' ? EMP : FIL);
        return r === 'ok' ? 'moved' : r;
      }
      if (commons && commons.length) {
        for (const [c, v] of commons) { this.assign(c, v); this.reasonLine[c] = -3; }
        const st2 = this.propagate(cap);
        if (st2 === 'budget') return 'budget';
        if (st2 !== 'ok') {
          const D = this.conflictDecisions(stack);
          const bt = this.decimateBackjump(stack, D, cap);
          return bt === 'ok' ? 'backjumped' : bt;
        }
        return 'moved';
      }
      const impact = a1 * a2;
      if (!best || impact > best.impact) best = { cell, impact };
    }
    return best || 'moved';
  }

  branchGroup(cells, budget) {
    // cells: ordered by |belief| desc. Commit preferred values with per-cell backtracking.
    if (this.work > budget) return 'budget';
    if (this.unknowns === 0) return this.verify() ? 'solved' : 'contra';
    let ci = 0;
    while (ci < cells.length && this.grid[cells[ci]] !== UNK) ci++;
    if (ci >= cells.length) return this.dfs(budget);
    const cell = cells[ci];
    const rest = cells.slice(ci + 1);
    const pref = this.belief[cell] >= 0 ? FIL : EMP;
    const mark = this.trail.length;
    this.assign(cell, pref);
    let st = this.propagate(budget);
    let res = st === 'ok' ? this.branchGroup(rest, budget) : st;
    if (res === 'solved' || res === 'budget') return res;
    this.undo(mark);
    const mark2 = this.trail.length;
    this.assign(cell, pref === FIL ? EMP : FIL);
    st = this.propagate(budget);
    res = st === 'ok' ? this.dfs(budget) : st;
    if (res === 'solved') return 'solved';
    this.undo(mark2);
    return res === 'budget' ? 'budget' : 'contra';
  }

  dfs(budget) {
    this.nodes++;
    while (true) {
      if (this.work > budget) return 'budget';
      if (this.unknowns === 0) return this.verify() ? 'solved' : 'contra';
      if (this.bpUnknownsAtLast === 0 || this.unknowns < this.bpUnknownsAtLast * 0.55) {
        this.runBP(6, 0.35, budget);
        if (this.work > budget) return 'budget';
        if (this.unknowns === 0) return this.verify() ? 'solved' : 'contra';
      }
      const sizes = this.components();
      let focusComp = 0;
      for (let i = 1; i < sizes.length; i++) if (sizes[i] < sizes[focusComp]) focusComp = i;
      // group decimation with tail probing, recursive per-cell backtracking
      const group = [];
      for (let c = 0; c < this.N; c++) {
        if (this.comp[c] !== focusComp) continue;
        const b = Math.abs(this.belief[c]);
        if (b >= this.thresh) group.push([b, c]);
      }
      if (group.length >= 8) {
        group.sort((x, y) => y[0] - x[0] || x[1] - y[1]);
        const top = group.slice(0, 48);
        const tail = top.slice(-10).map(x => x[1]);
        const pr0 = this.probePool(tail, budget);
        if (pr0.status === 'contra' || pr0.status === 'budget') return pr0.status;
        if (pr0.status === 'moved') continue;
        if (this.unknowns === 0) return this.verify() ? 'solved' : 'contra';
        const res = this.branchGroup(top.map(x => x[1]), budget);
        if (res === 'solved' || res === 'budget') return res;
        // group exhausted: fall through to line/cell branching
      }
      this.refreshCounts();
      const pool = [];
      let bestLine = -1, bestLineTotal = Infinity;
      for (let li = 0; li < this.lines.length; li++) {
        const t = this.lineTotal[li];
        if (t > 1 && t < bestLineTotal) {
          const idx = this.lines[li].idx;
          let touches = false;
          for (let i = 0; i < idx.length; i++) if (this.comp[idx[i]] === focusComp) { touches = true; break; }
          if (touches) { bestLineTotal = t; bestLine = li; }
        }
      }
      for (let c = 0; c < this.N; c++) {
        if (this.comp[c] !== focusComp) continue;
        const s2 = Math.min(this.lineTotal[this.cellRow[c]], this.lineTotal[this.cellCol[c]]);
        pool.push([s2, c]);
      }
      pool.sort((x, y) => x[0] - y[0] || x[1] - y[1]);
      const poolCells = pool.slice(0, 48).map(x => x[1]);
      let pr = { status: 'stuck', best: null };
      if (bestLineTotal > 48) {
        pr = this.probePool(poolCells, budget);
        if (pr.status === 'contra' || pr.status === 'budget') return pr.status;
        if (pr.status === 'moved') continue;
        if (this.unknowns === 0) return this.verify() ? 'solved' : 'contra';
      }
      if (bestLine >= 0 && bestLineTotal <= 48) {
        const pls = this.placements(bestLine, 48);
        if (pls && pls.length > 1) {
          const line = this.lines[bestLine];
          const scored = pls.map(pl => {
            let sc = 0;
            for (let i = 0; i < pl.length; i++) {
              const cell = line.idx[i];
              if (this.grid[cell] !== UNK) continue;
              sc += pl[i] === FIL ? this.belief[cell] : -this.belief[cell];
            }
            return [sc, pl];
          });
          scored.sort((x, y) => y[0] - x[0]);
          for (const [, pl] of scored) {
            const mark = this.trail.length;
            let ok = true;
            for (let i = 0; i < pl.length; i++) {
              const cell = line.idx[i];
              if (this.grid[cell] === UNK) { if (!this.assign(cell, pl[i])) { ok = false; break; } }
            }
            let res = 'contra';
            if (ok) {
              const st = this.propagate(budget);
              res = st === 'ok' ? this.dfs(budget) : st;
            }
            if (res === 'solved') return 'solved';
            this.undo(mark);
            if (res === 'budget') return 'budget';
          }
          return 'contra';
        }
      }
      let cell;
      if (pr.best) cell = pr.best.cell;
      else cell = poolCells[0];
      let order = this.belief[cell] >= 0 ? [FIL, EMP] : [EMP, FIL];
      if (this.flipProb > 0 && this.branchRnd() < this.flipProb) order = [order[1], order[0]];
      for (const v of order) {
        const mark = this.trail.length;
        this.assign(cell, v);
        const st = this.propagate(budget);
        let res = st === 'ok' ? this.dfs(budget) : st;
        if (res === 'solved') return 'solved';
        this.undo(mark);
        if (res === 'budget') return 'budget';
      }
      return 'contra';
    }
  }

  solveRound(budget, opts = {}) {
    const { seed = 1, damping = 0.35, thresh = 12, noise = 0, bpIters = 26, repairSweeps = 50, reinf = 0, flipProb = 0, engine = 'classic', probeDecide = false } = opts;
    this.thresh = thresh;
    this.flipProb = flipProb;
    this.probeDecide = probeDecide;
    this.branchRnd = mulberry32(seed * 31 + 7);
    this.grid.fill(0);
    this.trail.length = 0;
    this._pendingContra = false;
    for (const a of this.rowAssigned) a.length = 0;
    for (const a of this.colAssigned) a.length = 0;
    this.unknowns = this.N;
    this.queue.length = 0; this.inQ.fill(0);
    this.countDirty.fill(1);
    this.decisionOf.fill(-1);
    this.conflictLine = -1;
    for (let i = 0; i < this.lines.length; i++) this.lineUnk[i] = this.lines[i].idx.length;
    this.lineFilW.fill(0); this.lineEmpW.fill(0);
    this.bpVer.fill(-1);
    this.bpUnknownsAtLast = 0;
    const rnd = mulberry32(seed);
    for (let i = 0; i < this.N; i++) {
      this.rowMsg[i] = noise ? (rnd() * 2 - 1) * noise : 0;
      this.colMsg[i] = noise ? (rnd() * 2 - 1) * noise : 0;
    }
    this.enqueueAll();
    const st = this.propagate(budget);
    if (st !== 'ok') return st === 'budget' ? 'budget' : 'contra';
    if (this.unknowns === 0) return this.verify() ? 'solved' : 'contra';
    // Apply root facts proven in earlier rounds (failed-literal / common-
    // implication fixings and level-0 CDCL assertions are globally valid).
    this.curLevel = 0;
    if (this.rootFacts && this.rootFacts.size) {
      for (const [c, v] of this.rootFacts) if (this.grid[c] === UNK) this.assign(c, v);
      const st2 = this.propagate(budget);
      if (st2 !== 'ok') return st2 === 'budget' ? 'budget' : 'contra';
      if (this.unknowns === 0) return this.verify() ? 'solved' : 'contra';
    }
    this.runBP(bpIters, damping, budget, reinf);
    if (this.work > budget) return 'budget';
    if (this.repair(this.work + (budget - this.work) * 0.08, repairSweeps, seed + 77)) return 'solved';
    if (this.work > budget) return 'budget';
    if (this.walkRepair(this.work + (budget - this.work) * 0.08, seed + 555)) return 'solved';
    if (this.work > budget) return 'budget';
    if (engine === 'cdcl') {
      const probeCap = this.work + (budget - this.work) * 0.18;
      const pr = this.probeRoot(probeCap);
      if (pr === 'solved' || pr === 'contra') return pr;
      if (this.work > budget) return 'budget';
      return this.cdclSolve(budget, seed);
    }
    const stack = [];
    let minUnkSeen = this.unknowns, workAtMin = this.work;
    let dec = this.decimateLoop(budget, damping, reinf, stack);
    if (dec === 'solved' || dec === 'contra' || dec === 'stuck') return dec;
    if (this.work > budget) return 'budget';
    if (this.repair(this.work + (budget - this.work) * 0.1, repairSweeps, seed + 131)) return 'solved';
    if (this.work > budget) return 'budget';
    while (true) {
      const res = this.dfs(budget);
      if (res !== 'contra') return res;
      if (!stack.length) return 'contra';
      const all = new Set(stack.map((_, i) => i));
      const bt = this.decimateBackjump(stack, all, budget);
      if (bt === 'budget') return 'budget';
      if (bt === 'exhausted') return 'contra';
      dec = this.decimateLoop(budget, damping, reinf, stack);
      if (dec === 'solved' || dec === 'contra' || dec === 'stuck') return dec;
      if (this.work > budget) return 'budget';
    }
  }

  // One staged attempt with a named parameter mode. Budget is an absolute work cap.
  attemptRound(budget, mode, seed) {
    const modes = {
      classicBase: { thresh: 12, noise: 0, damping: 0.35, bpIters: 22, repairSweeps: 50 },
      classicDamp6: { thresh: 18, noise: 0, damping: 0.6, bpIters: 40, repairSweeps: 60 },
      classicDamp7: { thresh: 18, noise: 0.5, damping: 0.7, bpIters: 50, repairSweeps: 80 },
      classicVar: { thresh: 14, noise: 1.5, damping: 0.55, bpIters: 40, repairSweeps: 80, flipProb: 0.3 },
      classicProbe: { thresh: 12, noise: 0, damping: 0.35, bpIters: 22, repairSweeps: 50, probeDecide: true },
      cdcl: { thresh: 18, noise: 0, damping: 0.6, bpIters: 40, repairSweeps: 60, engine: 'cdcl' },
      cdcl7: { thresh: 18, noise: 0.5, damping: 0.7, bpIters: 50, repairSweeps: 80, engine: 'cdcl' },
    };
    return this.solveRound(budget, { ...(modes[mode] || modes.classicBase), seed });
  }

  solve(budget, opts = {}) {
    const seed0 = opts.seed || 7;
    const rounds = [
      { thresh: 12, noise: 0, damping: 0.35, bpIters: 22, repairSweeps: 50, frac: 0.55 },
      { thresh: 16, noise: 0.8, damping: 0.45, bpIters: 32, repairSweeps: 60, flipProb: 0.15, frac: 0.5 },
      { thresh: 18, noise: 0, damping: 0.6, bpIters: 40, repairSweeps: 60, engine: 'cdcl', frac: 0.55 },
      { thresh: 14, noise: 1.5, damping: 0.55, bpIters: 40, repairSweeps: 80, flipProb: 0.3, frac: 0.5 },
      { thresh: 18, noise: 0.5, damping: 0.7, bpIters: 50, repairSweeps: 80, engine: 'cdcl', frac: 1.0 },
    ];
    let res = 'budget';
    for (let r = 0; r < rounds.length; r++) {
      const remaining = budget - this.work;
      if (remaining <= 0) return 'budget';
      const cap = this.work + remaining * rounds[r].frac;
      res = this.solveRound(cap, { ...rounds[r], seed: seed0 + r * 101 });
      if (res === 'solved') return res;
      if (this.work >= budget) return 'budget';
      // 'contra' from a round = greedy/search dead end for that round only; keep trying other rounds.
    }
    return res;
  }

  gridText() {
    const out = [];
    for (let y = 0; y < this.H; y++) {
      let row = '';
      for (let x = 0; x < this.W; x++) row += this.grid[y * this.W + x] === FIL ? '#' : '.';
      out.push(row);
    }
    return out.join('\n') + '\n';
  }
}


// ---- driver: solve every instance in the input dir within one work budget ----
// TOTAL_WORK is calibrated in work units (not wall time): local runs measure
// roughly 33M work per CPU-second, so 750M targets ~37s of sandbox CPU at an
// assumed 20M/s, keeping margin inside the 60s wall for the whole set.
const TOTAL_WORK = 750000000;
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const puzzles = [];
for (const id of readdirSync(I).sort()) {
  const p = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  mkdirSync(join(O, id), { recursive: true });
  const rows = Array.from({ length: p.H }, () => '.'.repeat(p.W));
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
  puzzles.push({ id, p, s: null, solved: false });
}
let spentTotal = 0;
function attempt(pz, budget, mode, seed) {
  if (pz.solved || budget <= 0) return;
  if (!pz.s) pz.s = new Solver(pz.p);
  const before = pz.s.work;
  const res = pz.s.attemptRound(pz.s.work + budget, mode, seed);
  spentTotal += pz.s.work - before;
  if (res === 'solved' && pz.s.verify()) {
    pz.solved = true;
    writeFileSync(join(O, pz.id, 'solution.txt'), pz.s.gridText());
    pz.s = null;
  } else if (mode.startsWith('classic') && pz.s.unknowns > pz.p.W * pz.p.H * 0.4) {
    pz.classicStall = true;
  }
  if (!pz.solved && pz.s) pz.lastUnkFrac = pz.s.unknowns / (pz.p.W * pz.p.H);
}
for (const pz of [...puzzles].sort((a, b) => a.p.W * a.p.H - b.p.W * b.p.H)) {
  attempt(pz, 25000000 + pz.p.W * pz.p.H * 5000, 'classicBase', 7);
  if (spentTotal > TOTAL_WORK) break;
}
const modeCycle = ['classicBase', 'classicProbe', 'cdcl', 'classicDamp6', 'cdcl7', 'classicVar'];
let pass = 0;
while (spentTotal < TOTAL_WORK - 40000000) {
  const uns = puzzles.filter((pz) => !pz.solved).sort((a, b) => b.p.W * b.p.H - a.p.W * a.p.H);
  if (!uns.length) break;
  const mode = modeCycle[pass % modeCycle.length];
  pass++;
  for (const pz of uns) {
    const rem = TOTAL_WORK - spentTotal;
    const share = Math.max(80000000, Math.floor(rem / uns.length));
    const m = pz.classicStall ? ['classicProbe', 'cdcl', 'classicVar', 'cdcl7'][pass % 4] : mode;
    attempt(pz, Math.min(share, rem), m, 1000 + pass * 977 + puzzles.indexOf(pz));
    if (spentTotal >= TOTAL_WORK - 40000000) break;
  }
}
