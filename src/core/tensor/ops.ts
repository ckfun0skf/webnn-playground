import { makeResult, sizeOf, Tensor, type Shape } from "./tensor";
import type { Rng } from "./random";

/* ------------------------------------------------------------------ */
/* Broadcasting helpers                                                */
/* ------------------------------------------------------------------ */

function broadcastShape(a: Shape, b: Shape): Shape {
  const n = Math.max(a.length, b.length);
  const out: number[] = new Array(n);
  for (let i = 0; i < n; i += 1) {
    const da = a[a.length - n + i] ?? 1;
    const db = b[b.length - n + i] ?? 1;
    if (da !== db && da !== 1 && db !== 1) {
      throw new Error(`Cannot broadcast shapes [${a.join(",")}] and [${b.join(",")}].`);
    }
    out[i] = Math.max(da, db);
  }
  return out;
}

/** Map each output element to the flat index of the (broadcast) source element. */
function broadcastIndex(src: Shape, out: Shape): Int32Array {
  const size = sizeOf(out);
  const map = new Int32Array(size);
  const n = out.length;
  const offset = n - src.length;
  const strides: number[] = new Array(n).fill(0);
  let stride = 1;
  for (let i = src.length - 1; i >= 0; i -= 1) {
    strides[i + offset] = src[i] === 1 ? 0 : stride;
    stride *= src[i];
  }
  const index = new Array(n).fill(0);
  let flat = 0;
  for (let i = 0; i < size; i += 1) {
    map[i] = flat;
    for (let d = n - 1; d >= 0; d -= 1) {
      index[d] += 1;
      flat += strides[d];
      if (index[d] < out[d]) break;
      flat -= strides[d] * index[d];
      index[d] = 0;
    }
  }
  return map;
}

type Mode = "same" | "scalar" | "suffix" | "general";

function sameShape(a: Shape, b: Shape): boolean {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

function modeFor(src: Tensor, out: Shape): Mode {
  if (sameShape(src.shape, out)) return "same";
  if (src.size === 1) return "scalar";
  const offset = out.length - src.shape.length;
  if (offset >= 0 && src.shape.every((v, i) => v === out[offset + i])) return "suffix";
  return "general";
}

function indexer(src: Tensor, out: Shape): (i: number) => number {
  const mode = modeFor(src, out);
  if (mode === "same") return (i) => i;
  if (mode === "scalar") return () => 0;
  if (mode === "suffix") {
    const n = src.size;
    return (i) => i % n;
  }
  const map = broadcastIndex(src.shape, out);
  return (i) => map[i];
}

function binary(
  a: Tensor,
  b: Tensor,
  forward: (x: number, y: number) => number,
  gradA: (x: number, y: number, out: number) => number,
  gradB: (x: number, y: number, out: number) => number,
): Tensor {
  const shape = broadcastShape(a.shape, b.shape);
  const size = sizeOf(shape);
  const ia = indexer(a, shape);
  const ib = indexer(b, shape);
  const data = new Float32Array(size);
  const ad = a.data;
  const bd = b.data;
  for (let i = 0; i < size; i += 1) data[i] = forward(ad[ia(i)], bd[ib(i)]);
  return makeResult(data, shape, [a, b], (out) => {
    const g = out.grad!;
    if (a.requiresGrad) {
      const ga = a.ensureGrad();
      for (let i = 0; i < size; i += 1) {
        const ai = ia(i);
        ga[ai] += g[i] * gradA(ad[ai], bd[ib(i)], data[i]);
      }
    }
    if (b.requiresGrad) {
      const gb = b.ensureGrad();
      for (let i = 0; i < size; i += 1) {
        const bi = ib(i);
        gb[bi] += g[i] * gradB(ad[ia(i)], bd[bi], data[i]);
      }
    }
  });
}

/* ------------------------------------------------------------------ */
/* Elementwise binary                                                  */
/* ------------------------------------------------------------------ */

export function add(a: Tensor, b: Tensor): Tensor {
  // Fast path: identical shapes (residual connections, etc.).
  if (sameShape(a.shape, b.shape)) {
    const size = a.size;
    const data = new Float32Array(size);
    for (let i = 0; i < size; i += 1) data[i] = a.data[i] + b.data[i];
    return makeResult(data, a.shape, [a, b], (out) => {
      const g = out.grad!;
      if (a.requiresGrad) {
        const ga = a.ensureGrad();
        for (let i = 0; i < size; i += 1) ga[i] += g[i];
      }
      if (b.requiresGrad) {
        const gb = b.ensureGrad();
        for (let i = 0; i < size; i += 1) gb[i] += g[i];
      }
    });
  }
  return binary(a, b, (x, y) => x + y, () => 1, () => 1);
}

export const sub = (a: Tensor, b: Tensor) => binary(a, b, (x, y) => x - y, () => 1, () => -1);
export const mul = (a: Tensor, b: Tensor) => binary(a, b, (x, y) => x * y, (_x, y) => y, (x) => x);
export const div = (a: Tensor, b: Tensor) =>
  binary(a, b, (x, y) => x / y, (_x, y) => 1 / y, (x, y) => -x / (y * y));

/* ------------------------------------------------------------------ */
/* Elementwise unary                                                   */
/* ------------------------------------------------------------------ */

export function unary(
  a: Tensor,
  forward: (x: number) => number,
  derivative: (x: number, y: number) => number,
): Tensor {
  const size = a.size;
  const data = new Float32Array(size);
  const ad = a.data;
  for (let i = 0; i < size; i += 1) data[i] = forward(ad[i]);
  return makeResult(data, a.shape, [a], (out) => {
    const g = out.grad!;
    const ga = a.ensureGrad();
    for (let i = 0; i < size; i += 1) ga[i] += g[i] * derivative(ad[i], data[i]);
  });
}

export const neg = (a: Tensor) => unary(a, (x) => -x, () => -1);
export const exp = (a: Tensor) => unary(a, Math.exp, (_x, y) => y);
export const log = (a: Tensor) => unary(a, (x) => Math.log(x), (x) => 1 / x);
export const sqrt = (a: Tensor) => unary(a, Math.sqrt, (_x, y) => 0.5 / y);
export const abs = (a: Tensor) => unary(a, Math.abs, (x) => (x > 0 ? 1 : x < 0 ? -1 : 0));
export const sin = (a: Tensor) => unary(a, Math.sin, Math.cos);
export const cos = (a: Tensor) => unary(a, Math.cos, (x) => -Math.sin(x));
export const square = (a: Tensor) => unary(a, (x) => x * x, (x) => 2 * x);
export const addScalar = (a: Tensor, s: number) => unary(a, (x) => x + s, () => 1);
export const mulScalar = (a: Tensor, s: number) => unary(a, (x) => x * s, () => s);
export const powScalar = (a: Tensor, p: number) =>
  unary(a, (x) => x ** p, (x) => p * x ** (p - 1));

/* ------------------------------------------------------------------ */
/* Matrix multiplication                                               */
/* ------------------------------------------------------------------ */

/** C[M,N] += A[M,K] · B[K,N] */
function mmNN(A: Float32Array, ao: number, B: Float32Array, bo: number, C: Float32Array, co: number, M: number, K: number, N: number) {
  for (let i = 0; i < M; i += 1) {
    const ci = co + i * N;
    const ai = ao + i * K;
    for (let k = 0; k < K; k += 1) {
      const av = A[ai + k];
      if (av === 0) continue;
      const bk = bo + k * N;
      for (let j = 0; j < N; j += 1) C[ci + j] += av * B[bk + j];
    }
  }
}

/** C[M,K] += A[M,N] · B[K,N]ᵀ */
function mmNT(A: Float32Array, ao: number, B: Float32Array, bo: number, C: Float32Array, co: number, M: number, N: number, K: number) {
  for (let i = 0; i < M; i += 1) {
    const ai = ao + i * N;
    const ci = co + i * K;
    for (let k = 0; k < K; k += 1) {
      const bk = bo + k * N;
      let sum = 0;
      for (let j = 0; j < N; j += 1) sum += A[ai + j] * B[bk + j];
      C[ci + k] += sum;
    }
  }
}

/** C[K,N] += A[M,K]ᵀ · B[M,N] */
function mmTN(A: Float32Array, ao: number, B: Float32Array, bo: number, C: Float32Array, co: number, M: number, K: number, N: number) {
  for (let i = 0; i < M; i += 1) {
    const ai = ao + i * K;
    const bi = bo + i * N;
    for (let k = 0; k < K; k += 1) {
      const av = A[ai + k];
      if (av === 0) continue;
      const ck = co + k * N;
      for (let j = 0; j < N; j += 1) C[ck + j] += av * B[bi + j];
    }
  }
}

/**
 * Matrix product over the last two dims.
 * - `b` 2-D: `a` may have any leading dims ([..., M, K] · [K, N]).
 * - otherwise both operands must share identical leading (batch) dims.
 */
export function matmul(a: Tensor, b: Tensor): Tensor {
  if (a.ndim < 1 || b.ndim < 2) throw new Error("matmul expects a ≥1-D and b ≥2-D.");
  const K = a.shape[a.ndim - 1];
  if (b.shape[b.ndim - 2] !== K) {
    throw new Error(`matmul shape mismatch: [${a.shape.join(",")}] · [${b.shape.join(",")}].`);
  }
  const N = b.shape[b.ndim - 1];
  if (b.ndim === 2) {
    const M = a.size / K;
    const shape = [...a.shape.slice(0, -1), N];
    const data = new Float32Array(M * N);
    mmNN(a.data, 0, b.data, 0, data, 0, M, K, N);
    return makeResult(data, shape, [a, b], (out) => {
      const g = out.grad!;
      if (a.requiresGrad) mmNT(g, 0, b.data, 0, a.ensureGrad(), 0, M, N, K);
      if (b.requiresGrad) mmTN(a.data, 0, g, 0, b.ensureGrad(), 0, M, K, N);
    });
  }
  const M = a.shape[a.ndim - 2];
  const batchShape = a.shape.slice(0, -2);
  if (!sameShape(batchShape, b.shape.slice(0, -2))) {
    throw new Error(`matmul batch mismatch: [${a.shape.join(",")}] · [${b.shape.join(",")}].`);
  }
  const batch = sizeOf(batchShape);
  const data = new Float32Array(batch * M * N);
  for (let s = 0; s < batch; s += 1) mmNN(a.data, s * M * K, b.data, s * K * N, data, s * M * N, M, K, N);
  return makeResult(data, [...batchShape, M, N], [a, b], (out) => {
    const g = out.grad!;
    for (let s = 0; s < batch; s += 1) {
      if (a.requiresGrad) mmNT(g, s * M * N, b.data, s * K * N, a.ensureGrad(), s * M * K, M, N, K);
      if (b.requiresGrad) mmTN(a.data, s * M * K, g, s * M * N, b.ensureGrad(), s * K * N, M, K, N);
    }
  });
}

/* ------------------------------------------------------------------ */
/* Shape ops                                                           */
/* ------------------------------------------------------------------ */

export function reshape(a: Tensor, shape: Shape): Tensor {
  const resolved = [...shape];
  const inferred = resolved.indexOf(-1);
  if (inferred >= 0) {
    const known = resolved.reduce((p, v, i) => (i === inferred ? p : p * v), 1);
    resolved[inferred] = a.size / known;
  }
  if (sizeOf(resolved) !== a.size) throw new Error(`Cannot reshape [${a.shape.join(",")}] to [${shape.join(",")}].`);
  return makeResult(a.data, resolved, [a], (out) => {
    const g = out.grad!;
    const ga = a.ensureGrad();
    for (let i = 0; i < a.size; i += 1) ga[i] += g[i];
  });
}

/** General axis permutation (copying). */
export function permute(a: Tensor, axes: number[]): Tensor {
  const n = a.ndim;
  const outShape = axes.map((ax) => a.shape[ax]);
  const inStrides = new Array(n);
  let stride = 1;
  for (let i = n - 1; i >= 0; i -= 1) {
    inStrides[i] = stride;
    stride *= a.shape[i];
  }
  const permStrides = axes.map((ax) => inStrides[ax]);
  const size = a.size;
  const map = new Int32Array(size);
  const index = new Array(n).fill(0);
  let flat = 0;
  for (let i = 0; i < size; i += 1) {
    map[i] = flat;
    for (let d = n - 1; d >= 0; d -= 1) {
      index[d] += 1;
      flat += permStrides[d];
      if (index[d] < outShape[d]) break;
      flat -= permStrides[d] * index[d];
      index[d] = 0;
    }
  }
  const data = new Float32Array(size);
  for (let i = 0; i < size; i += 1) data[i] = a.data[map[i]];
  return makeResult(data, outShape, [a], (out) => {
    const g = out.grad!;
    const ga = a.ensureGrad();
    for (let i = 0; i < size; i += 1) ga[map[i]] += g[i];
  });
}

/** Swap the last two dims. */
export function transpose(a: Tensor): Tensor {
  const axes = a.shape.map((_, i) => i);
  const n = axes.length;
  [axes[n - 1], axes[n - 2]] = [axes[n - 2], axes[n - 1]];
  return permute(a, axes);
}

/* ------------------------------------------------------------------ */
/* Reductions                                                          */
/* ------------------------------------------------------------------ */

export function sum(a: Tensor): Tensor {
  let total = 0;
  for (let i = 0; i < a.size; i += 1) total += a.data[i];
  return makeResult(new Float32Array([total]), [], [a], (out) => {
    const g = out.grad![0];
    const ga = a.ensureGrad();
    for (let i = 0; i < a.size; i += 1) ga[i] += g;
  });
}

export function mean(a: Tensor): Tensor {
  return mulScalar(sum(a), 1 / a.size);
}

/** Sum over the leading dims, keeping the last dim (used for bias-style reductions). */
export function sumRows(a: Tensor): Tensor {
  const D = a.shape[a.ndim - 1];
  const rows = a.size / D;
  const data = new Float32Array(D);
  for (let r = 0; r < rows; r += 1) for (let j = 0; j < D; j += 1) data[j] += a.data[r * D + j];
  return makeResult(data, [D], [a], (out) => {
    const g = out.grad!;
    const ga = a.ensureGrad();
    for (let r = 0; r < rows; r += 1) for (let j = 0; j < D; j += 1) ga[r * D + j] += g[j];
  });
}

/* ------------------------------------------------------------------ */
/* Softmax family (over the last dim)                                  */
/* ------------------------------------------------------------------ */

export function softmax(a: Tensor): Tensor {
  const D = a.shape[a.ndim - 1];
  const rows = a.size / D;
  const data = new Float32Array(a.size);
  for (let r = 0; r < rows; r += 1) {
    const o = r * D;
    let max = -Infinity;
    for (let j = 0; j < D; j += 1) max = Math.max(max, a.data[o + j]);
    let total = 0;
    for (let j = 0; j < D; j += 1) {
      const e = Math.exp(a.data[o + j] - max);
      data[o + j] = e;
      total += e;
    }
    for (let j = 0; j < D; j += 1) data[o + j] /= total;
  }
  return makeResult(data, a.shape, [a], (out) => {
    const g = out.grad!;
    const ga = a.ensureGrad();
    for (let r = 0; r < rows; r += 1) {
      const o = r * D;
      let dot = 0;
      for (let j = 0; j < D; j += 1) dot += g[o + j] * data[o + j];
      for (let j = 0; j < D; j += 1) ga[o + j] += data[o + j] * (g[o + j] - dot);
    }
  });
}

/**
 * Mean softmax cross-entropy between logits [N, C] and integer class targets.
 * Fused for numerical stability. Optional label smoothing.
 */
export function crossEntropy(logits: Tensor, targets: ArrayLike<number>, smoothing = 0): Tensor {
  const C = logits.shape[logits.ndim - 1];
  const N = logits.size / C;
  const probs = new Float32Array(logits.size);
  let loss = 0;
  const off = smoothing / C;
  const on = 1 - smoothing + off;
  for (let r = 0; r < N; r += 1) {
    const o = r * C;
    let max = -Infinity;
    for (let j = 0; j < C; j += 1) max = Math.max(max, logits.data[o + j]);
    let total = 0;
    for (let j = 0; j < C; j += 1) {
      const e = Math.exp(logits.data[o + j] - max);
      probs[o + j] = e;
      total += e;
    }
    const logTotal = Math.log(total);
    for (let j = 0; j < C; j += 1) {
      probs[o + j] /= total;
      const target = j === targets[r] ? on : off;
      if (target > 0) loss -= target * (logits.data[o + j] - max - logTotal);
    }
  }
  return makeResult(new Float32Array([loss / N]), [], [logits], (out) => {
    const g = out.grad![0] / N;
    const ga = logits.ensureGrad();
    for (let r = 0; r < N; r += 1) {
      const o = r * C;
      for (let j = 0; j < C; j += 1) ga[o + j] += g * (probs[o + j] - (j === targets[r] ? on : off));
    }
  });
}

/* ------------------------------------------------------------------ */
/* Neural-network specific ops                                         */
/* ------------------------------------------------------------------ */

/** Row lookup: weight [V, D], ids → [...idsShape, D]. */
export function embedding(weight: Tensor, ids: ArrayLike<number>, idsShape: Shape): Tensor {
  const D = weight.shape[1];
  const n = ids.length;
  const data = new Float32Array(n * D);
  for (let i = 0; i < n; i += 1) data.set(weight.data.subarray(ids[i] * D, ids[i] * D + D), i * D);
  return makeResult(data, [...idsShape, D], [weight], (out) => {
    const g = out.grad!;
    const gw = weight.ensureGrad();
    for (let i = 0; i < n; i += 1) {
      const wo = ids[i] * D;
      for (let j = 0; j < D; j += 1) gw[wo + j] += g[i * D + j];
    }
  });
}

/** Layer normalization over the last dim with learned gain and bias. */
export function layerNorm(x: Tensor, gamma: Tensor, beta: Tensor, eps = 1e-5): Tensor {
  const D = x.shape[x.ndim - 1];
  const rows = x.size / D;
  const data = new Float32Array(x.size);
  const xhat = new Float32Array(x.size);
  const invStd = new Float32Array(rows);
  for (let r = 0; r < rows; r += 1) {
    const o = r * D;
    let m = 0;
    for (let j = 0; j < D; j += 1) m += x.data[o + j];
    m /= D;
    let v = 0;
    for (let j = 0; j < D; j += 1) v += (x.data[o + j] - m) ** 2;
    v /= D;
    const is = 1 / Math.sqrt(v + eps);
    invStd[r] = is;
    for (let j = 0; j < D; j += 1) {
      const h = (x.data[o + j] - m) * is;
      xhat[o + j] = h;
      data[o + j] = h * gamma.data[j] + beta.data[j];
    }
  }
  return makeResult(data, x.shape, [x, gamma, beta], (out) => {
    const g = out.grad!;
    if (gamma.requiresGrad || beta.requiresGrad) {
      const gg = gamma.ensureGrad();
      const gb = beta.ensureGrad();
      for (let r = 0; r < rows; r += 1) {
        const o = r * D;
        for (let j = 0; j < D; j += 1) {
          gg[j] += g[o + j] * xhat[o + j];
          gb[j] += g[o + j];
        }
      }
    }
    if (x.requiresGrad) {
      const gx = x.ensureGrad();
      for (let r = 0; r < rows; r += 1) {
        const o = r * D;
        let sumDh = 0;
        let sumDhX = 0;
        for (let j = 0; j < D; j += 1) {
          const dh = g[o + j] * gamma.data[j];
          sumDh += dh;
          sumDhX += dh * xhat[o + j];
        }
        for (let j = 0; j < D; j += 1) {
          const dh = g[o + j] * gamma.data[j];
          gx[o + j] += (invStd[r] / D) * (D * dh - sumDh - xhat[o + j] * sumDhX);
        }
      }
    }
  });
}

/** Inverted dropout. Identity when `p` is 0. */
export function dropout(x: Tensor, p: number, rng: Rng): Tensor {
  if (p <= 0) return x;
  const scale = 1 / (1 - p);
  const mask = new Float32Array(x.size);
  for (let i = 0; i < x.size; i += 1) mask[i] = rng() >= p ? scale : 0;
  const data = new Float32Array(x.size);
  for (let i = 0; i < x.size; i += 1) data[i] = x.data[i] * mask[i];
  return makeResult(data, x.shape, [x], (out) => {
    const g = out.grad!;
    const gx = x.ensureGrad();
    for (let i = 0; i < x.size; i += 1) gx[i] += g[i] * mask[i];
  });
}

/** Causal mask over the last two dims [.., T, T]: positions j > i get -1e9 (no gradient). */
export function causalMask(scores: Tensor): Tensor {
  const T = scores.shape[scores.ndim - 1];
  const blocks = scores.size / (T * T);
  const data = scores.data.slice();
  for (let b = 0; b < blocks; b += 1) {
    const o = b * T * T;
    for (let i = 0; i < T; i += 1) for (let j = i + 1; j < T; j += 1) data[o + i * T + j] = -1e9;
  }
  return makeResult(data, scores.shape, [scores], (out) => {
    const g = out.grad!;
    const gs = scores.ensureGrad();
    for (let b = 0; b < blocks; b += 1) {
      const o = b * T * T;
      for (let i = 0; i < T; i += 1) for (let j = 0; j <= i; j += 1) gs[o + i * T + j] += g[o + i * T + j];
    }
  });
}

/* ------------------------------------------------------------------ */
/* Losses on raw tensors                                               */
/* ------------------------------------------------------------------ */

export function mseLoss(pred: Tensor, target: Tensor): Tensor {
  return mean(square(sub(pred, target)));
}

export function maeLoss(pred: Tensor, target: Tensor): Tensor {
  return mean(abs(sub(pred, target)));
}

export function huberLoss(pred: Tensor, target: Tensor, delta = 1): Tensor {
  const diff = sub(pred, target);
  const h = unary(
    diff,
    (x) => (Math.abs(x) <= delta ? 0.5 * x * x : delta * (Math.abs(x) - 0.5 * delta)),
    (x) => (Math.abs(x) <= delta ? x : delta * Math.sign(x)),
  );
  return mean(h);
}
