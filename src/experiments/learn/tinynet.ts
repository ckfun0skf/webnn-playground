import { createRng } from "../../core/tensor";

/*
 * A network small enough to read: one input x, an optional hidden layer, one output.
 * Every weight is a plain number so the page can show it, let you drag it, and draw what
 * each neuron contributes. Training is full-batch gradient descent with Adam, written out by hand.
 */

export type Activation = "linear" | "relu";

export interface NetSpec {
  /** Hidden neurons; 0 means a single neuron straight from x to the output. */
  hidden: number;
  activation: Activation;
  bias: boolean;
  /** "sigmoid" squashes the answer into 0…1 (a probability). */
  output: "linear" | "sigmoid";
  /** The output just adds up the hidden neurons: every v stays 1 and c stays 0. */
  sumOut?: boolean;
  /** The output's own bias c stays 0. */
  keepC?: boolean;
}

/**
 * With no hidden layer: ŷ = out(w₀·x + b₀).
 * With one: hᵢ = act(wᵢ·x + bᵢ), ŷ = out(Σ vᵢ·hᵢ + c).
 */
export interface Params {
  w: number[];
  b: number[];
  v: number[];
  c: number;
}

export interface Point {
  x: number;
  y: number;
}

export const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));
const act = (a: Activation, z: number) => (a === "relu" ? Math.max(0, z) : z);
const slope = (a: Activation, z: number) => (a === "relu" ? (z > 0 ? 1 : 0) : 1);

/** Starting weights: given ones, or seeded random ones with bends spread across the plot. */
export function initParams(spec: NetSpec, seed: number, given?: Partial<Params>): Params {
  const rng = createRng(seed);
  const n = Math.max(1, spec.hidden);
  const r = (s: number) => (rng() * 2 - 1) * s;
  const p: Params = {
    w: Array.from({ length: n }, () => r(1)),
    b: Array.from({ length: n }, () => (spec.bias ? r(spec.hidden ? 2.5 : 1) : 0)),
    v: Array.from({ length: spec.hidden }, () => (spec.sumOut ? 1 : r(0.8))),
    c: 0,
  };
  return { ...p, ...structuredClone(given ?? {}) };
}

export interface Trace {
  /** Each hidden neuron's value (after its activation). */
  h: number[];
  /** Each hidden neuron's share of the output sum (vᵢ·hᵢ). */
  parts: number[];
  y: number;
}

export function forward(spec: NetSpec, p: Params, x: number): Trace {
  let sum: number;
  let h: number[] = [];
  let parts: number[] = [];
  if (!spec.hidden) sum = p.w[0] * x + (spec.bias ? p.b[0] : 0);
  else {
    h = p.w.map((w, i) => act(spec.activation, w * x + (spec.bias ? p.b[i] : 0)));
    parts = h.map((v, i) => p.v[i] * v);
    sum = parts.reduce((a, b) => a + b, 0) + (spec.bias ? p.c : 0);
  }
  return { h, parts, y: spec.output === "sigmoid" ? sigmoid(sum) : sum };
}

/** Mean squared error between answers and targets (for yes/no answers, the Brier score). */
export function error(spec: NetSpec, p: Params, data: Point[]): number {
  let e = 0;
  for (const d of data) e += (forward(spec, p, d.x).y - d.y) ** 2;
  return e / Math.max(1, data.length);
}

/** Gradient of the loss (½·MSE, or cross-entropy for a sigmoid output: both give ŷ − y at the sum). */
export function gradients(spec: NetSpec, p: Params, data: Point[]): Params {
  const g: Params = { w: p.w.map(() => 0), b: p.b.map(() => 0), v: p.v.map(() => 0), c: 0 };
  const n = data.length;
  for (const d of data) {
    const dSum = (forward(spec, p, d.x).y - d.y) / n;
    if (!spec.hidden) {
      g.w[0] += dSum * d.x;
      if (spec.bias) g.b[0] += dSum;
      continue;
    }
    g.c += spec.bias ? dSum : 0;
    for (let i = 0; i < spec.hidden; i += 1) {
      const z = p.w[i] * d.x + (spec.bias ? p.b[i] : 0);
      g.v[i] += dSum * act(spec.activation, z);
      const dz = dSum * p.v[i] * slope(spec.activation, z);
      g.w[i] += dz * d.x;
      if (spec.bias) g.b[i] += dz;
    }
  }
  return g;
}

/** Adam state: running averages of each gradient and its square. */
export interface Trainer {
  m: Params;
  s: Params;
  t: number;
}

const zeros = (p: Params): Params => ({ w: p.w.map(() => 0), b: p.b.map(() => 0), v: p.v.map(() => 0), c: 0 });
export const newTrainer = (p: Params): Trainer => ({ m: zeros(p), s: zeros(p), t: 0 });

/** Whether training moves the output weights v and the output bias c. */
const trainsV = (spec: NetSpec) => spec.hidden > 0 && !spec.sumOut;
const trainsC = (spec: NetSpec) => spec.hidden > 0 && spec.bias && !spec.sumOut && !spec.keepC;

/**
 * One step of Adam on the whole data set. Mutates `p` and `tr`. With `only`, just that hidden
 * neuron's w and b move, and the v of every neuron (how much each adds): the other bends stay put.
 */
export function trainStep(spec: NetSpec, p: Params, tr: Trainer, data: Point[], lr: number, only?: number): void {
  const g = gradients(spec, p, data);
  tr.t += 1;
  const b1 = 0.9;
  const b2 = 0.999;
  const fix1 = 1 - b1 ** tr.t;
  const fix2 = 1 - b2 ** tr.t;
  const update = (key: "w" | "b" | "v") =>
    p[key].forEach((_, i) => {
      if (only !== undefined && key !== "v" && i !== only) return;
      tr.m[key][i] = b1 * tr.m[key][i] + (1 - b1) * g[key][i];
      tr.s[key][i] = b2 * tr.s[key][i] + (1 - b2) * g[key][i] ** 2;
      p[key][i] -= (lr * (tr.m[key][i] / fix1)) / (Math.sqrt(tr.s[key][i] / fix2) + 1e-8);
    });
  update("w");
  if (spec.bias) update("b");
  if (trainsV(spec)) update("v");
  if (trainsC(spec) && only === undefined) {
    tr.m.c = b1 * tr.m.c + (1 - b1) * g.c;
    tr.s.c = b2 * tr.s.c + (1 - b2) * g.c ** 2;
    p.c -= (lr * (tr.m.c / fix1)) / (Math.sqrt(tr.s.c / fix2) + 1e-8);
  }
}

/** One plain gradient-descent step: every weight moves against its gradient, scaled by `lr`. */
export function descentStep(spec: NetSpec, p: Params, data: Point[], lr: number): void {
  const g = gradients(spec, p, data);
  p.w = p.w.map((v, i) => v - lr * g.w[i]);
  if (spec.bias) p.b = p.b.map((v, i) => v - lr * g.b[i]);
  if (trainsV(spec)) p.v = p.v.map((v, i) => v - lr * g.v[i]);
  if (trainsC(spec)) p.c -= lr * g.c;
}

/** The same weights with one more hidden neuron. */
export function addNeuron(p: Params, w: number, b: number, v: number): Params {
  return { w: [...p.w, w], b: [...p.b, b], v: [...p.v, v], c: p.c };
}

/**
 * The best bend for hidden neuron `i` while the other bends stay put; how much each neuron adds
 * (its v) settles around it. A ReLU neuron can sit dead, bent outside the data, so it starts from
 * bends all across the plot, both ways round, and keeps the best.
 */
export function fitNeuron(spec: NetSpec, p: Params, data: Point[], i: number, { steps = 300, lr = 0.05 } = {}): Params {
  let best = p;
  let bestError = error(spec, p, data);
  const xs = data.map((d) => d.x);
  const lo = Math.min(...xs);
  const hi = Math.max(...xs);
  const starts: (null | [number, number])[] = [null];
  for (let k = 0; k <= 12; k += 1) for (const w of [1, -1]) starts.push([w, lo + ((hi - lo) * k) / 12]);
  for (const start of starts) {
    {
      const q: Params = { w: [...p.w], b: [...p.b], v: [...p.v], c: p.c };
      if (start) {
        const [w, bend] = start;
        q.w[i] = w;
        q.b[i] = -w * bend;
        q.v[i] = 0;
      }
      const tr = newTrainer(q);
      for (let s = 0; s < steps; s += 1) trainStep(spec, q, tr, data, lr, i);
      const e = error(spec, q, data);
      if (e < bestError) {
        best = q;
        bestError = e;
      }
    }
  }
  return best;
}

/** Evenly spaced x values with a little seeded noise on y. */
export function sample(f: (x: number) => number, { from = -3, to = 3, count = 25, noise = 0, seed = 1 } = {}): Point[] {
  const rng = createRng(seed);
  return Array.from({ length: count }, (_, i) => {
    const x = from + ((to - from) * i) / (count - 1);
    return { x, y: f(x) + (rng() * 2 - 1) * noise };
  });
}

/** Training has stopped improving: the error fell by under 1% over the last `window` steps. */
export function plateaued(errors: number[], window = 150): boolean {
  if (errors.length < window * 2) return false;
  const now = errors[errors.length - 1];
  const before = errors[errors.length - 1 - window];
  return before - now < 0.01 * before;
}
