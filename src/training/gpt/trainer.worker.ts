/// <reference lib="webworker" />
import { GPT } from "../../core/nn";
import { optimizers, schedules, type Optimizer } from "../../core/optim";
import { createRng, crossEntropy, noGrad, type Rng } from "../../core/tensor";
import { tokenizers, type Tokenizer } from "../../data/text";
import { trainStepFlops, type FromWorker, type TLConfig, type ToWorker, type TokenTrace } from "./protocol";

const post = (m: FromWorker, transfer: Transferable[] = []) => (self as unknown as Worker).postMessage(m, transfer);

let config: TLConfig;
let model: GPT;
let optimizer: Optimizer;
let tokenizer: Tokenizer;
let train: Int32Array;
let val: Int32Array;
let rng: Rng;
let step = 0;
let running = false;
let lastLoss = NaN;
let lastVal: number | null = null;
let timer: ReturnType<typeof setTimeout> | undefined;
let lastSample = 0;
let lastProgress = 0;
let tokensSeen = 0;
let windowStart = 0;

function batch(data: Int32Array, B: number, T: number) {
  const x = new Int32Array(B * T);
  const y = new Int32Array(B * T);
  for (let b = 0; b < B; b += 1) {
    const o = rng.int(Math.max(1, data.length - T - 1));
    for (let t = 0; t < T; t += 1) {
      x[b * T + t] = data[o + t];
      y[b * T + t] = data[o + t + 1];
    }
  }
  return { x, y };
}

function currentLr(): number {
  return config.lr * schedules.get(config.schedule).factor(step, config.steps);
}

function trainStep(): number {
  const T = config.context;
  const B = config.batch;
  const { x, y } = batch(train, B, T);
  model.train(true);
  optimizer.zeroGrad();
  const loss = crossEntropy(model.logits(x, B, T), y);
  loss.backward();
  // Gradient clipping keeps small transformers stable at higher learning rates.
  let norm = 0;
  for (const p of model.parameters()) if (p.grad) for (let i = 0; i < p.grad.length; i += 1) norm += p.grad[i] ** 2;
  norm = Math.sqrt(norm);
  if (norm > 1) for (const p of model.parameters()) if (p.grad) for (let i = 0; i < p.grad.length; i += 1) p.grad[i] /= norm;
  optimizer.lr = currentLr();
  optimizer.step();
  step += 1;
  tokensSeen += B * T;
  return loss.item();
}

function validate(): number | null {
  if (val.length < config.context + 2) return null;
  return noGrad(() => {
    model.eval();
    let total = 0;
    for (let i = 0; i < 4; i += 1) {
      const { x, y } = batch(val, 8, config.context);
      total += crossEntropy(model.logits(x, 8, config.context), y).item();
    }
    return total / 4;
  });
}

function generate(prompt: string, length: number, temperature: number): string {
  return noGrad(() => {
    model.eval();
    const ids = Array.from(tokenizer.encode(prompt));
    if (!ids.length) ids.push(rng.int(tokenizer.vocab.length));
    const out: number[] = [];
    const V = tokenizer.vocab.length;
    for (let i = 0; i < length; i += 1) {
      const ctx = ids.slice(-config.context);
      const logits = model.logits(ctx, 1, ctx.length);
      const last = logits.data.subarray((ctx.length - 1) * V, ctx.length * V);
      let max = -Infinity;
      for (let v = 0; v < V; v += 1) max = Math.max(max, last[v]);
      const probs = new Float64Array(V);
      let sum = 0;
      for (let v = 0; v < V; v += 1) sum += probs[v] = Math.exp((last[v] - max) / Math.max(0.05, temperature));
      let r = rng() * sum;
      let next = V - 1;
      for (let v = 0; v < V; v += 1) {
        r -= probs[v];
        if (r <= 0) {
          next = v;
          break;
        }
      }
      ids.push(next);
      out.push(next);
    }
    return tokenizer.decode(out);
  });
}

/** Top-2 principal components of the token embedding matrix via power iteration. */
function embeddingPCA(): Float32Array {
  const W = model.tokenEmbedding.weight;
  const [V, D] = W.shape;
  const mean = new Float64Array(D);
  for (let v = 0; v < V; v += 1) for (let d = 0; d < D; d += 1) mean[d] += W.data[v * D + d] / V;
  const X = new Float64Array(V * D);
  for (let v = 0; v < V; v += 1) for (let d = 0; d < D; d += 1) X[v * D + d] = W.data[v * D + d] - mean[d];
  const comps: Float64Array[] = [];
  for (let c = 0; c < 2; c += 1) {
    let u: Float64Array = new Float64Array(D).map((_, i) => Math.sin(i * 1.7 + c * 3.1 + 0.5));
    for (let it = 0; it < 60; it += 1) {
      const proj = new Float64Array(V);
      for (let v = 0; v < V; v += 1) for (let d = 0; d < D; d += 1) proj[v] += X[v * D + d] * u[d];
      const next = new Float64Array(D);
      for (let v = 0; v < V; v += 1) for (let d = 0; d < D; d += 1) next[d] += X[v * D + d] * proj[v];
      for (const prev of comps) {
        let dot = 0;
        for (let d = 0; d < D; d += 1) dot += next[d] * prev[d];
        for (let d = 0; d < D; d += 1) next[d] -= dot * prev[d];
      }
      let n = 0;
      for (let d = 0; d < D; d += 1) n += next[d] ** 2;
      n = Math.sqrt(n) || 1;
      u = next.map((x) => x / n);
    }
    comps.push(u);
  }
  const out = new Float32Array(V * 2);
  for (let v = 0; v < V; v += 1)
    for (let c = 0; c < 2; c += 1) {
      let s = 0;
      for (let d = 0; d < D; d += 1) s += X[v * D + d] * comps[c][d];
      out[v * 2 + c] = s;
    }
  return out;
}

function probe(id: number, text: string) {
  const ids = Array.from(tokenizer.encode(text)).slice(-config.context);
  if (!ids.length) return;
  const T = ids.length;
  const V = tokenizer.vocab.length;
  const { attention, probs } = noGrad(() => {
    model.eval();
    model.setCapture(true);
    const logits = model.logits(ids, 1, T);
    const attention = model.blocks.map((b) => b.attn.lastAttention!.data.slice());
    model.setCapture(false);
    const probs = new Float32Array(T * V);
    for (let t = 0; t < T; t += 1) {
      let max = -Infinity;
      for (let v = 0; v < V; v += 1) max = Math.max(max, logits.data[t * V + v]);
      let sum = 0;
      for (let v = 0; v < V; v += 1) sum += probs[t * V + v] = Math.exp(logits.data[t * V + v] - max);
      for (let v = 0; v < V; v += 1) probs[t * V + v] /= sum;
    }
    return { attention, probs };
  });
  const embedding = embeddingPCA();
  post(
    { type: "probe", id, tokens: ids.map((i) => tokenizer.vocab[i]), attention, heads: config.heads, probs, embedding, vocab: tokenizer.vocab },
    [...attention.map((a) => a.buffer), probs.buffer, embedding.buffer],
  );
}

/** Measures this device's training speed on a small model, in floating-point operations per ms. */
function benchmark(id: number) {
  const c = { layers: 2, dim: 32, heads: 4, context: 32, batch: 8 };
  const V = 64;
  const r = createRng(1);
  const m = new GPT({ vocabSize: V, contextLength: c.context, dim: c.dim, heads: c.heads, layers: c.layers, dropout: 0, seed: 1 });
  const opt = optimizers.get("adamw").create(m.parameters(), { lr: 0.001, beta1: 0.9, beta2: 0.99, weightDecay: 0.01 });
  const ids = Int32Array.from({ length: c.batch * c.context }, () => r.int(V));
  const run = () => {
    opt.zeroGrad();
    crossEntropy(m.logits(ids, c.batch, c.context), ids).backward();
    opt.step();
  };
  run();
  const t0 = performance.now();
  let n = 0;
  while (n < 3 || performance.now() - t0 < 250) {
    run();
    n += 1;
  }
  const ms = (performance.now() - t0) / n;
  post({ type: "benchmark", id, flopsPerMs: trainStepFlops(c, V) / ms });
}

function sample(probs: Float64Array, sum: number): number {
  let r = rng() * sum;
  for (let v = 0; v < probs.length; v += 1) {
    r -= probs[v];
    if (r <= 0) return v;
  }
  return probs.length - 1;
}

/** Picks one next token and records what every layer did at the last position. */
function trace(id: number, base: number[], temperature: number) {
  const ids = base.length ? base : [rng.int(tokenizer.vocab.length)];
  const ctx = ids.slice(-config.context);
  const T = ctx.length;
  const V = tokenizer.vocab.length;
  const D = config.dim;
  const H = config.heads;
  const lastRow = (t: Float32Array, width: number) => t.slice((T - 1) * width, T * width);
  const result = noGrad(() => {
    model.eval();
    model.setCapture(true);
    const logits = model.logits(ctx, 1, T);
    const embedding = lastRow(model.lastEmbedding!.data, D);
    const attention = model.blocks.map((b) => {
      const a = b.attn.lastAttention!.data; // [1, H, T, T]
      const out = new Float32Array(H * T);
      for (let h = 0; h < H; h += 1) for (let j = 0; j < T; j += 1) out[h * T + j] = a[(h * T + (T - 1)) * T + j];
      return out;
    });
    const hidden = model.blocks.map((b) => lastRow(b.lastHidden!.data, 4 * D));
    const residual = model.blocks.map((b) => lastRow(b.lastOut!.data, D));
    model.setCapture(false);
    const last = logits.data.subarray((T - 1) * V, T * V);
    let max = -Infinity;
    for (let v = 0; v < V; v += 1) max = Math.max(max, last[v]);
    const plain = new Float64Array(V);
    let plainSum = 0;
    for (let v = 0; v < V; v += 1) plainSum += plain[v] = Math.exp(last[v] - max);
    const tempered = new Float64Array(V);
    let sum = 0;
    for (let v = 0; v < V; v += 1) sum += tempered[v] = Math.exp((last[v] - max) / Math.max(0.05, temperature));
    const next = sample(tempered, sum);
    const order = Array.from({ length: V }, (_, v) => v).sort((a, b) => plain[b] - plain[a]).slice(0, 12);
    const t: TokenTrace = {
      context: ctx.map((i) => tokenizer.vocab[i]),
      embedding,
      attention,
      hidden,
      residual,
      top: order.map((v) => ({ token: tokenizer.vocab[v], p: plain[v] / plainSum })),
      chosen: tokenizer.vocab[next],
      chosenP: plain[next] / plainSum,
      heads: H,
    };
    return { next, t };
  });
  const buffers = [result.t.embedding, ...result.t.attention, ...result.t.hidden, ...result.t.residual].map((a) => a.buffer);
  post({ type: "traced", id, ids: [...ids, result.next], trace: result.t }, buffers);
}

function sendProgress() {
  const now = performance.now();
  const elapsed = (now - windowStart) / 1000;
  post({ type: "progress", step, loss: lastLoss, valLoss: lastVal, tokensPerSec: elapsed > 0 ? tokensSeen / elapsed : 0, lr: currentLr(), running });
  if (elapsed > 2) {
    windowStart = now;
    tokensSeen = 0;
  }
  lastProgress = now;
}

function loop() {
  if (!running) return;
  const start = performance.now();
  while (performance.now() - start < 60 && step < config.steps) {
    lastLoss = trainStep();
    if (step % 50 === 0) lastVal = validate();
  }
  if (!Number.isFinite(lastLoss) || step >= config.steps) running = false;
  const now = performance.now();
  if (now - lastProgress > 120 || !running) sendProgress();
  if (now - lastSample > 2500 || !running) {
    lastSample = now;
    post({ type: "sample", step, text: generate("\n", 180, 0.8) });
  }
  if (running) timer = setTimeout(loop, 0);
}

self.onmessage = (event: MessageEvent<ToWorker>) => {
  const m = event.data;
  try {
    if (m.type === "init") {
      clearTimeout(timer);
      running = false;
      config = m.config;
      rng = createRng(config.seed);
      tokenizer = tokenizers.get(config.tokenizer ?? "char").build(m.text, { vocabSize: config.vocabSize });
      const all = tokenizer.encode(m.text);
      const cut = Math.floor(all.length * 0.9);
      train = all.slice(0, cut);
      val = all.slice(cut);
      if (train.length < config.context + 2) throw new Error("The corpus is too short for this context length.");
      model = new GPT({ vocabSize: tokenizer.vocab.length, contextLength: config.context, dim: config.dim, heads: config.heads, layers: config.layers, dropout: config.dropout, seed: config.seed });
      optimizer = optimizers.get("adamw").create(model.parameters(), { lr: config.lr, beta1: 0.9, beta2: 0.99, weightDecay: 0.01 });
      if (m.weights) model.loadStateDict(m.weights);
      step = m.step ?? 0;
      lastLoss = NaN;
      lastVal = validate();
      post({ type: "ready", vocab: tokenizer.vocab, params: model.parameterCount(), trainTokens: train.length });
      sendProgress();
    } else if (m.type === "play") {
      if (!running && step < config.steps) {
        running = true;
        windowStart = performance.now();
        tokensSeen = 0;
        loop();
      }
    } else if (m.type === "pause") {
      running = false;
      clearTimeout(timer);
      sendProgress();
    } else if (m.type === "set") {
      Object.assign(config, m.patch);
      sendProgress();
    } else if (m.type === "probe") probe(m.id, m.text);
    else if (m.type === "benchmark") benchmark(m.id);
    else if (m.type === "export") post({ type: "exported", id: m.id, weights: model.stateDict(), vocab: tokenizer.vocab, step });
    else if (m.type === "trace") trace(m.id, m.prompt !== undefined ? Array.from(tokenizer.encode(m.prompt)) : m.ids, m.temperature);
    else if (m.type === "generate") post({ type: "generated", id: m.id, text: generate(m.prompt, m.length, m.temperature) });
  } catch (error) {
    running = false;
    post({ type: "error", message: error instanceof Error ? error.message : String(error) });
  }
};
