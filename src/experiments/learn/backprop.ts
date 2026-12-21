import type { Params } from "./tinynet";

/*
 * The backpropagation lesson's network: x → two ReLU neurons → ŷ, judged on one example by
 * error = (ŷ − y)². Every value of the forward pass and every slope of the backward pass is kept,
 * so the page can show where each slope comes from: (slope of what it feeds) × (what comes in).
 * The page calls weights knobs, the gap |ŷ − y| the miss, and a slope a knob's blame.
 */

export type WeightKey = "w" | "b" | "v" | "c";
export interface WeightRef {
  key: WeightKey;
  i: number;
}

/** Every weight, in the order the page lists them: neuron 1, neuron 2, then the output. */
export const WEIGHTS: WeightRef[] = [
  { key: "w", i: 0 },
  { key: "b", i: 0 },
  { key: "w", i: 1 },
  { key: "b", i: 1 },
  { key: "v", i: 0 },
  { key: "v", i: 1 },
  { key: "c", i: 0 },
];

/** Neuron 1 is on, neuron 2 is off: the network answers ŷ = 1.5 where it should say 3. */
export const START: Params = { w: [0.5, -0.5], b: [0.5, 0.5], v: [1, 0.5], c: 0 };
export const EXAMPLE = { x: 2, y: 3 };
/** How far a nudge pushes a weight. */
export const NUDGE = 0.1;
export const LEARNING_RATE = 0.05;

/** The examples of the "which weight moves most" rounds, one training step each. */
export const ROUNDS: { x: number; y: number; why: string }[] = [
  {
    x: 2,
    y: 3,
    why: "The input 2 is a strong signal, and w₁ carries it into the only awake neuron. Neuron 2 sleeps, so its knobs stay still.",
  },
  {
    x: -2,
    y: 2,
    why: "−2 puts neuron 1 to sleep and wakes neuron 2. Neuron 1’s knobs freeze; v₂ carries neuron 2’s strong output straight to the answer.",
  },
  {
    x: 0.5,
    y: 3.5,
    why: "0.5 is a weak signal, so the input knobs w₁ and w₂ barely turn. A bias always carries a full 1: b₁ wins.",
  },
];

/** The last step's examples: the network learns them all by itself, step after step. */
export const FINALE: { x: number; y: number }[] = [
  { x: -2.5, y: 3 },
  { x: -1.5, y: 2 },
  { x: -0.5, y: 1.2 },
  { x: 0.5, y: 1.4 },
  { x: 1.5, y: 2.4 },
  { x: 2.5, y: 3.4 },
];
export const FINALE_RATE = 0.03;
/** Close enough: the average miss the last step asks for. */
export const FINALE_GOAL = 0.08;

export interface Pass {
  x: number;
  y: number;
  z: number[];
  h: number[];
  yhat: number;
  error: number;
  /** Slope of the error with respect to ŷ, each h and each z: how much it changes per unit pushed. */
  dy: number;
  dh: number[];
  dz: number[];
  /** Slope of the error with respect to every weight. */
  grad: Params;
}

export function pass(p: Params, x: number, y: number): Pass {
  const z = p.w.map((w, i) => w * x + p.b[i]);
  const h = z.map((v) => Math.max(0, v));
  const yhat = h.reduce((s, v, i) => s + p.v[i] * v, p.c);
  const dy = 2 * (yhat - y);
  const dh = p.v.map((v) => dy * v);
  const dz = dh.map((d, i) => (z[i] > 0 ? d : 0));
  // `|| 0` turns −0 (an off neuron times a negative x) into 0.
  const grad: Params = { w: dz.map((d) => d * x || 0), b: [...dz], v: h.map((v) => dy * v || 0), c: dy };
  return { x, y, z, h, yhat, error: (yhat - y) ** 2, dy, dh, dz, grad };
}

export const valueOf = (p: Params, r: WeightRef) => (r.key === "c" ? p.c : p[r.key][r.i]);

export function withValue(p: Params, r: WeightRef, value: number): Params {
  const q: Params = { w: [...p.w], b: [...p.b], v: [...p.v], c: p.c };
  if (r.key === "c") q.c = value;
  else q[r.key][r.i] = value;
  return q;
}

/** How much the error changes when one weight is pushed up by `d`. */
export function nudgeEffect(p: Params, r: WeightRef, x: number, y: number, d = NUDGE): number {
  return pass(withValue(p, r, valueOf(p, r) + d), x, y).error - pass(p, x, y).error;
}

/** What comes into a weight: x for a first-layer weight, the neuron's h for v, 1 for a bias. */
export function inputOf(ps: Pass, r: WeightRef): number {
  return r.key === "w" ? ps.x : r.key === "v" ? ps.h[r.i] : 1;
}

/** The slope of what a weight feeds: its neuron's z, or ŷ. */
export function afterOf(ps: Pass, r: WeightRef): number {
  return r.key === "w" || r.key === "b" ? ps.dz[r.i] : ps.dy;
}

export const slopeOf = (ps: Pass, r: WeightRef) => valueOf(ps.grad, r);

/** One training step: every weight moves against its slope. */
export function update(p: Params, grad: Params, lr = LEARNING_RATE): Params {
  return { w: p.w.map((v, i) => v - lr * grad.w[i]), b: p.b.map((v, i) => v - lr * grad.b[i]), v: p.v.map((v, i) => v - lr * grad.v[i]), c: p.c - lr * grad.c };
}

/** The weight with the steepest slope: the one a step moves most. */
export function steepest(grad: Params): WeightRef {
  return WEIGHTS.reduce((best, r) => (Math.abs(valueOf(grad, r)) > Math.abs(valueOf(grad, best)) ? r : best));
}

export const same = (a: WeightRef | null | undefined, b: WeightRef | null | undefined) => !!a && !!b && a.key === b.key && a.i === b.i;

const SUB = "₁₂₃₄₅₆₇₈₉";
export const weightName = (r: WeightRef) => (r.key === "c" ? "c" : `${r.key}${SUB[r.i]}`);

/** The parameters at the start of each round: the rounds train one after another. */
export function roundStarts(): Params[] {
  const out: Params[] = [];
  let p = START;
  for (const r of ROUNDS) {
    out.push(p);
    p = update(p, pass(p, r.x, r.y).grad);
  }
  return out;
}

/** How far the answer is from the right one. */
export const missOf = (ps: Pass) => Math.abs(ps.yhat - ps.y);

/** How much the miss changes when one weight is pushed up by `d`. */
export function nudgeMiss(p: Params, r: WeightRef, x: number, y: number, d = NUDGE): number {
  return missOf(pass(withValue(p, r, valueOf(p, r) + d), x, y)) - missOf(pass(p, x, y));
}

/** The slopes averaged over several examples. */
export function batchGrad(p: Params, points: { x: number; y: number }[]): Params {
  const gs = points.map((e) => pass(p, e.x, e.y).grad);
  const avg = (f: (g: Params) => number) => gs.reduce((s, g) => s + f(g), 0) / gs.length;
  return { w: [0, 1].map((i) => avg((g) => g.w[i])), b: [0, 1].map((i) => avg((g) => g.b[i])), v: [0, 1].map((i) => avg((g) => g.v[i])), c: avg((g) => g.c) };
}

export const averageMiss = (p: Params, points: { x: number; y: number }[]) => points.reduce((s, e) => s + missOf(pass(p, e.x, e.y)), 0) / points.length;

/** The network's answer for x. */
export const answerOf = (p: Params, x: number) => pass(p, x, 0).yhat;
