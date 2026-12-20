import { describe, expect, it } from "vitest";
import * as T from "./index";
import { applyActivation, activations, GPT, Linear, Sequential, Activation } from "../nn";
import { optimizers } from "../optim";

const rng = T.createRng(1);
const randn = (shape: number[], scale = 1) => {
  const t = T.Tensor.zeros(shape, true);
  for (let i = 0; i < t.size; i += 1) t.data[i] = rng.normal() * scale;
  return t;
};

/** Compare analytic gradients against central finite differences. */
function gradCheck(inputs: T.Tensor[], f: () => T.Tensor, tol = 2e-2) {
  for (const x of inputs) x.grad = null;
  f().backward();
  for (const x of inputs) {
    const analytic = x.grad ? x.grad.slice() : new Float32Array(x.size);
    for (let i = 0; i < x.size; i += 1) {
      const orig = x.data[i];
      const eps = 1e-2;
      x.data[i] = orig + eps;
      const plus = T.noGrad(() => f().item());
      x.data[i] = orig - eps;
      const minus = T.noGrad(() => f().item());
      x.data[i] = orig;
      const numeric = (plus - minus) / (2 * eps);
      const scale = Math.max(1, Math.abs(numeric), Math.abs(analytic[i]));
      expect(Math.abs(numeric - analytic[i]) / scale).toBeLessThan(tol);
    }
  }
}

const reduce = (t: T.Tensor) => {
  // Weighted sum so every element gets a distinct upstream gradient.
  const w = new T.Tensor(Float32Array.from({ length: t.size }, (_, i) => Math.sin(i + 1)), t.shape);
  return T.sum(T.mul(t, w));
};

describe("tensor ops gradients", () => {
  it("broadcast add / mul / sub / div", () => {
    const a = randn([3, 4]);
    const b = randn([4]);
    const c = randn([3, 1]);
    gradCheck([a, b, c], () => reduce(T.div(T.mul(T.sub(T.add(a, b), c), b), T.addScalar(T.square(c), 1))));
  });

  it("matmul 2-D and batched", () => {
    const a = randn([2, 3, 4]);
    const b = randn([4, 5]);
    gradCheck([a, b], () => reduce(T.matmul(a, b)));
    const c = randn([2, 3, 4]);
    const d = randn([2, 4, 2]);
    gradCheck([c, d], () => reduce(T.matmul(c, d)));
  });

  it("permute / reshape / transpose", () => {
    const a = randn([2, 3, 4]);
    gradCheck([a], () => reduce(T.permute(T.reshape(a, [3, 2, 4]), [2, 0, 1])));
    gradCheck([a], () => reduce(T.transpose(a)));
  });

  it("softmax, cross-entropy and layer norm", () => {
    const a = randn([3, 5]);
    gradCheck([a], () => reduce(T.softmax(a)));
    gradCheck([a], () => T.crossEntropy(a, [1, 4, 0]));
    gradCheck([a], () => T.crossEntropy(a, [1, 4, 0], 0.1));
    const g = randn([5]);
    const b = randn([5]);
    gradCheck([a, g, b], () => reduce(T.layerNorm(a, g, b)));
  });

  it("every registered activation", () => {
    for (const act of activations.list()) {
      const a = randn([6]);
      gradCheck([a], () => reduce(applyActivation(act.id, a)));
    }
  });

  it("embedding, causal mask and sumRows", () => {
    const w = randn([5, 3]);
    gradCheck([w], () => reduce(T.embedding(w, [0, 3, 3, 1], [2, 2])));
    const s = randn([2, 3, 3]);
    gradCheck([s], () => reduce(T.softmax(T.causalMask(s))));
    const r = randn([4, 3]);
    gradCheck([r], () => reduce(T.sumRows(r)));
  });

  it("regression losses", () => {
    const p = randn([4, 2]);
    const y = randn([4, 2]);
    y.requiresGrad = false;
    gradCheck([p], () => T.mseLoss(p, y));
    gradCheck([p], () => T.huberLoss(p, y));
  });
});

describe("training", () => {
  it("an MLP learns XOR with every optimizer", () => {
    const x = T.Tensor.from2D([[0, 0], [0, 1], [1, 0], [1, 1]]);
    const y = [0, 1, 1, 0];
    for (const opt of optimizers.list()) {
      const r = T.createRng(3);
      const model = new Sequential([new Linear(2, 8, { rng: r }), new Activation("tanh"), new Linear(8, 2, { rng: r })]);
      const hyper = Object.fromEntries(Object.entries(opt.hyper).map(([k, p]) => [k, p.default]));
      hyper.lr = opt.id === "sgd" || opt.id === "momentum" ? 0.3 : opt.id === "lion" ? 0.01 : 0.05;
      const o = opt.create(model.parameters(), hyper);
      let loss = 0;
      for (let i = 0; i < 600; i += 1) {
        o.zeroGrad();
        const l = T.crossEntropy(model.forward(x), y);
        l.backward();
        o.step();
        loss = l.item();
      }
      expect(loss, opt.id).toBeLessThan(0.1);
    }
  });

  it("a tiny GPT memorizes a repeating sequence", () => {
    const model = new GPT({ vocabSize: 4, contextLength: 8, dim: 16, heads: 2, layers: 1, dropout: 0, seed: 5 });
    const opt = optimizers.get("adam").create(model.parameters(), { lr: 0.01, beta1: 0.9, beta2: 0.999 });
    const seq = [0, 1, 2, 3, 0, 1, 2, 3, 0];
    let first = 0;
    let last = 0;
    for (let i = 0; i < 120; i += 1) {
      opt.zeroGrad();
      const logits = model.logits(seq.slice(0, 8), 1, 8);
      const loss = T.crossEntropy(logits, seq.slice(1, 9));
      loss.backward();
      opt.step();
      if (i === 0) first = loss.item();
      last = loss.item();
    }
    expect(last).toBeLessThan(first * 0.2);
  });
});
