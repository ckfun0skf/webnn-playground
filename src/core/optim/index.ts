import { Registry, type Descriptor, type HyperSchema } from "../registry";
import type { Tensor } from "../tensor";

export interface Optimizer {
  lr: number;
  step(): void;
  zeroGrad(): void;
}

type Hyper = Record<string, number | boolean>;

export interface OptimizerDescriptor extends Descriptor {
  /** Signature color for charts that compare optimizers. */
  color: string;
  update: string;
  hyper: HyperSchema;
  create(params: Tensor[], hyper: Hyper): Optimizer;
}

export const optimizers = new Registry<OptimizerDescriptor>("optimizer");

const lrParam = (value: number) => ({ kind: "number" as const, label: "Learning rate", default: value, min: 1e-5, max: 3, log: true });

/** Shared skeleton: per-parameter state buffers and a per-element update rule. */
function elementwise(
  params: Tensor[],
  hyper: Hyper,
  buffers: number,
  rule: (p: Float32Array, g: Float32Array, state: Float32Array[], lr: number, t: number) => void,
): Optimizer {
  const state = params.map((p) => Array.from({ length: buffers }, () => new Float32Array(p.size)));
  let t = 0;
  return {
    lr: Number(hyper.lr),
    step() {
      t += 1;
      params.forEach((p, i) => {
        if (p.grad) rule(p.data, p.grad, state[i], this.lr, t);
      });
    },
    zeroGrad() {
      for (const p of params) p.zeroGrad();
    },
  };
}

optimizers.register({
  id: "sgd",
  label: "SGD",
  color: "#94a3b8",
  update: "θ ← θ − η∇",
  hyper: { lr: lrParam(0.03) },
  create: (params, h) =>
    elementwise(params, h, 0, (p, g, _s, lr) => {
      for (let i = 0; i < p.length; i += 1) p[i] -= lr * g[i];
    }),
});

optimizers.register({
  id: "momentum",
  label: "Momentum",
  color: "#f59e0b",
  update: "v ← μv + ∇;  θ ← θ − ηv",
  hyper: {
    lr: lrParam(0.03),
    momentum: { kind: "number", label: "Momentum μ", default: 0.9, min: 0, max: 0.999, step: 0.001 },
    nesterov: { kind: "boolean", label: "Nesterov", default: false },
  },
  create: (params, h) => {
    const mu = Number(h.momentum);
    const nesterov = Boolean(h.nesterov);
    return elementwise(params, h, 1, (p, g, [v], lr) => {
      for (let i = 0; i < p.length; i += 1) {
        v[i] = mu * v[i] + g[i];
        p[i] -= lr * (nesterov ? g[i] + mu * v[i] : v[i]);
      }
    });
  },
});

optimizers.register({
  id: "adagrad",
  label: "Adagrad",
  color: "#22d3ee",
  update: "G ← G + ∇²;  θ ← θ − η∇/√G",
  hyper: { lr: lrParam(0.1) },
  create: (params, h) =>
    elementwise(params, h, 1, (p, g, [G], lr) => {
      for (let i = 0; i < p.length; i += 1) {
        G[i] += g[i] * g[i];
        p[i] -= (lr * g[i]) / (Math.sqrt(G[i]) + 1e-8);
      }
    }),
});

optimizers.register({
  id: "rmsprop",
  label: "RMSProp",
  color: "#a78bfa",
  update: "s ← ρs + (1−ρ)∇²;  θ ← θ − η∇/√s",
  hyper: {
    lr: lrParam(0.01),
    rho: { kind: "number", label: "Decay ρ", default: 0.9, min: 0, max: 0.999, step: 0.001 },
  },
  create: (params, h) => {
    const rho = Number(h.rho);
    return elementwise(params, h, 1, (p, g, [s], lr) => {
      for (let i = 0; i < p.length; i += 1) {
        s[i] = rho * s[i] + (1 - rho) * g[i] * g[i];
        p[i] -= (lr * g[i]) / (Math.sqrt(s[i]) + 1e-8);
      }
    });
  },
});

function adamFamily(decoupledDecay: boolean) {
  return (params: Tensor[], h: Hyper) => {
    const b1 = Number(h.beta1);
    const b2 = Number(h.beta2);
    const wd = Number(h.weightDecay ?? 0);
    return elementwise(params, h, 2, (p, g, [m, v], lr, t) => {
      const c1 = 1 - b1 ** t;
      const c2 = 1 - b2 ** t;
      for (let i = 0; i < p.length; i += 1) {
        m[i] = b1 * m[i] + (1 - b1) * g[i];
        v[i] = b2 * v[i] + (1 - b2) * g[i] * g[i];
        if (decoupledDecay) p[i] -= lr * wd * p[i];
        p[i] -= (lr * (m[i] / c1)) / (Math.sqrt(v[i] / c2) + 1e-8);
      }
    });
  };
}

const betas: HyperSchema = {
  beta1: { kind: "number", label: "β₁", default: 0.9, min: 0, max: 0.999, step: 0.001 },
  beta2: { kind: "number", label: "β₂", default: 0.999, min: 0.9, max: 0.9999, step: 0.0001 },
};

optimizers.register({
  id: "adam",
  label: "Adam",
  color: "#f472b6",
  update: "m̂/(√v̂+ε) with bias-corrected moments",
  hyper: { lr: lrParam(0.01), ...betas },
  create: adamFamily(false),
});

optimizers.register({
  id: "adamw",
  label: "AdamW",
  color: "#34d399",
  update: "Adam + decoupled weight decay",
  hyper: {
    lr: lrParam(0.01),
    ...betas,
    weightDecay: { kind: "number", label: "Weight decay", default: 0.01, min: 0, max: 0.5, step: 0.001 },
  },
  create: adamFamily(true),
});

optimizers.register({
  id: "lion",
  label: "Lion",
  color: "#fb7185",
  update: "θ ← θ − η·sign(β₁m + (1−β₁)∇)",
  hyper: {
    lr: lrParam(0.003),
    beta1: { kind: "number", label: "β₁", default: 0.9, min: 0, max: 0.999, step: 0.001 },
    beta2: { kind: "number", label: "β₂", default: 0.99, min: 0, max: 0.999, step: 0.001 },
  },
  create: (params, h) => {
    const b1 = Number(h.beta1);
    const b2 = Number(h.beta2);
    return elementwise(params, h, 1, (p, g, [m], lr) => {
      for (let i = 0; i < p.length; i += 1) {
        p[i] -= lr * Math.sign(b1 * m[i] + (1 - b1) * g[i]);
        m[i] = b2 * m[i] + (1 - b2) * g[i];
      }
    });
  },
});

/* ------------------------------------------------------------------ */
/* Learning-rate schedules                                             */
/* ------------------------------------------------------------------ */

export interface ScheduleDescriptor extends Descriptor {
  /** Multiplier on the base LR at `step` of `total`. */
  factor(step: number, total: number): number;
}

export const schedules = new Registry<ScheduleDescriptor>("schedule");
schedules.register({ id: "constant", label: "Constant", factor: () => 1 });
schedules.register({
  id: "cosine",
  label: "Cosine decay",
  factor: (s, n) => 0.5 * (1 + Math.cos(Math.PI * Math.min(1, s / Math.max(1, n)))),
});
schedules.register({
  id: "warmup-cosine",
  label: "Warmup + cosine",
  factor: (s, n) => {
    const warm = Math.max(1, Math.floor(n * 0.05));
    if (s < warm) return (s + 1) / warm;
    return 0.5 * (1 + Math.cos(Math.PI * Math.min(1, (s - warm) / Math.max(1, n - warm))));
  },
});
schedules.register({ id: "step", label: "Step ×0.5 / 25%", factor: (s, n) => 0.5 ** Math.floor((4 * s) / Math.max(1, n)) });
