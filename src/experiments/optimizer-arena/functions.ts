import { Registry, type Descriptor } from "../../core/registry";
import * as T from "../../core/tensor";

/**
 * Minimal algebra so each test function is written once and evaluated both on plain
 * numbers (surface rendering) and on autograd tensors (optimizer gradients).
 */
export interface Alg<V> {
  c(n: number): V;
  add(a: V, b: V): V;
  sub(a: V, b: V): V;
  mul(a: V, b: V): V;
  sq(a: V): V;
  sin(a: V): V;
  cos(a: V): V;
  exp(a: V): V;
  sqrt(a: V): V;
}

export const numAlg: Alg<number> = {
  c: (n) => n,
  add: (a, b) => a + b,
  sub: (a, b) => a - b,
  mul: (a, b) => a * b,
  sq: (a) => a * a,
  sin: Math.sin,
  cos: Math.cos,
  exp: Math.exp,
  sqrt: Math.sqrt,
};

export const tensorAlg: Alg<T.Tensor> = {
  c: (n) => T.Tensor.scalar(n),
  add: T.add,
  sub: T.sub,
  mul: T.mul,
  sq: T.square,
  sin: T.sin,
  cos: T.cos,
  exp: T.exp,
  sqrt: T.sqrt,
};

export interface SurfaceDescriptor extends Descriptor {
  formula: string;
  domain: [number, number, number, number];
  start: [number, number];
  minima: [number, number][];
  /** Suggested learning rate per optimizer id for this landscape. */
  lr: Record<string, number>;
  f<V>(A: Alg<V>, x: V, y: V): V;
}

export const surfaces = new Registry<SurfaceDescriptor>("surface");

surfaces.register({
  id: "rosenbrock",
  lr: { sgd: 0.0015, momentum: 0.0003, adagrad: 0.4, rmsprop: 0.01, adam: 0.06, adamw: 0.06, lion: 0.01 },
  label: "Rosenbrock",
  formula: "(1−x)² + 100(y−x²)²",
  domain: [-2, 2, -1, 3],
  start: [-1.6, 2.4],
  minima: [[1, 1]],
  f: (A, x, y) => A.add(A.sq(A.sub(A.c(1), x)), A.mul(A.c(100), A.sq(A.sub(y, A.sq(x))))),
});

surfaces.register({
  id: "ravine",
  lr: { sgd: 0.2, momentum: 0.03, adagrad: 0.8, rmsprop: 0.03, adam: 0.1, adamw: 0.1, lion: 0.03 },
  label: "Ill-conditioned ravine",
  formula: "0.05x² + 4y²",
  domain: [-5, 5, -2.5, 2.5],
  start: [-4.6, 1.9],
  minima: [[0, 0]],
  f: (A, x, y) => A.add(A.mul(A.c(0.05), A.sq(x)), A.mul(A.c(4), A.sq(y))),
});

surfaces.register({
  id: "saddle",
  lr: { sgd: 0.05, momentum: 0.01, adagrad: 0.3, rmsprop: 0.01, adam: 0.03, adamw: 0.03, lion: 0.01 },
  label: "Saddle escape",
  formula: "x² + y⁴/4 − y²/2",
  domain: [-2, 2, -2, 2],
  start: [-1.8, 0.0005],
  minima: [
    [0, 1],
    [0, -1],
  ],
  f: (A, x, y) => A.add(A.sq(x), A.sub(A.mul(A.c(0.25), A.sq(A.sq(y))), A.mul(A.c(0.5), A.sq(y)))),
});

surfaces.register({
  id: "himmelblau",
  lr: { sgd: 0.01, momentum: 0.002, adagrad: 0.6, rmsprop: 0.03, adam: 0.1, adamw: 0.1, lion: 0.03 },
  label: "Himmelblau",
  formula: "(x²+y−11)² + (x+y²−7)²",
  domain: [-5, 5, -5, 5],
  start: [-0.3, -0.9],
  minima: [
    [3, 2],
    [-2.805118, 3.131312],
    [-3.77931, -3.283186],
    [3.584428, -1.848126],
  ],
  f: (A, x, y) => A.add(A.sq(A.add(A.sq(x), A.sub(y, A.c(11)))), A.sq(A.add(x, A.sub(A.sq(y), A.c(7))))),
});

surfaces.register({
  id: "beale",
  lr: { sgd: 0.0002, momentum: 0.00005, adagrad: 0.5, rmsprop: 0.02, adam: 0.08, adamw: 0.08, lion: 0.02 },
  label: "Beale",
  formula: "(1.5−x+xy)² + (2.25−x+xy²)² + (2.625−x+xy³)²",
  domain: [-4.5, 4.5, -4.5, 4.5],
  start: [-1.2, -1.6],
  minima: [[3, 0.5]],
  f: (A, x, y) => {
    const y2 = A.sq(y);
    const t1 = A.add(A.sub(A.c(1.5), x), A.mul(x, y));
    const t2 = A.add(A.sub(A.c(2.25), x), A.mul(x, y2));
    const t3 = A.add(A.sub(A.c(2.625), x), A.mul(x, A.mul(y2, y)));
    return A.add(A.add(A.sq(t1), A.sq(t2)), A.sq(t3));
  },
});

surfaces.register({
  id: "rastrigin",
  lr: { sgd: 0.002, momentum: 0.0005, adagrad: 0.4, rmsprop: 0.02, adam: 0.1, adamw: 0.1, lion: 0.05 },
  label: "Rastrigin",
  formula: "20 + Σ x² − 10cos(2πx)",
  domain: [-5.12, 5.12, -5.12, 5.12],
  start: [4.3, 4.6],
  minima: [[0, 0]],
  f: (A, x, y) => {
    const term = (v: typeof x) => A.sub(A.sq(v), A.mul(A.c(10), A.cos(A.mul(A.c(2 * Math.PI), v))));
    return A.add(A.c(20), A.add(term(x), term(y)));
  },
});

surfaces.register({
  id: "ackley",
  lr: { sgd: 0.05, momentum: 0.01, adagrad: 0.5, rmsprop: 0.03, adam: 0.1, adamw: 0.1, lion: 0.03 },
  label: "Ackley",
  formula: "−20e^(−0.2√(½Σx²)) − e^(½Σcos 2πx) + e + 20",
  domain: [-4, 4, -4, 4],
  start: [3.1, -2.7],
  minima: [[0, 0]],
  f: (A, x, y) => {
    const r = A.sqrt(A.add(A.mul(A.c(0.5), A.add(A.sq(x), A.sq(y))), A.c(1e-9)));
    const c = A.mul(A.c(0.5), A.add(A.cos(A.mul(A.c(2 * Math.PI), x)), A.cos(A.mul(A.c(2 * Math.PI), y))));
    return A.add(A.sub(A.mul(A.c(-20), A.exp(A.mul(A.c(-0.2), r))), A.exp(c)), A.c(Math.E + 20));
  },
});

export function evalSurface(s: SurfaceDescriptor, x: number, y: number): number {
  return s.f(numAlg, x, y);
}

/** Pre-sampled surface for rendering: values on a res×res grid (row 0 = ymax). */
export interface SurfaceGrid {
  res: number;
  values: Float32Array;
  min: number;
  max: number;
  /** Map a raw value to [0, 1] on a log scale for coloring and height. */
  norm(v: number): number;
}

export function sampleSurface(s: SurfaceDescriptor, res: number): SurfaceGrid {
  const [x0, x1, y0, y1] = s.domain;
  const values = new Float32Array(res * res);
  let min = Infinity;
  let max = -Infinity;
  for (let r = 0; r < res; r += 1)
    for (let c = 0; c < res; c += 1) {
      const v = evalSurface(s, x0 + (c / (res - 1)) * (x1 - x0), y1 - (r / (res - 1)) * (y1 - y0));
      values[r * res + c] = v;
      min = Math.min(min, v);
      max = Math.max(max, v);
    }
  for (const [mx, my] of s.minima) min = Math.min(min, evalSurface(s, mx, my));
  const span = Math.log1p(max - min);
  return { res, values, min, max, norm: (v) => Math.max(0, Math.min(1, Math.log1p(Math.max(0, v - min)) / span)) };
}
