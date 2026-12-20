import { losses, type Task } from "../../core/loss";
import { Activation, buildModel, Dropout, Linear, type LayerSpec, type Sequential } from "../../core/nn";
import { optimizers, type Optimizer } from "../../core/optim";
import { createRng, mul, noGrad, Tensor, type Rng } from "../../core/tensor";
import { datasets2d, DOMAIN, features, makeDataset, type Point } from "../../data/datasets2d";

export interface HiddenLayer {
  units: number;
  activation: string;
}

export interface LabConfig {
  dataset: string;
  points: number;
  noise: number;
  trainRatio: number;
  seed: number;
  features: string[];
  hidden: HiddenLayer[];
  init: string;
  optimizer: string;
  hyper: Record<string, number | boolean>;
  loss: string;
  batchSize: number;
  l1: number;
  l2: number;
  dropout: number;
}

/** Snapshot of every recorded metric. Arrays are index-aligned with `steps`. */
export interface History {
  steps: number[];
  epochs: number[];
  trainLoss: number[];
  testLoss: number[];
  trainAcc: number[];
  testAcc: number[];
  /** [record][denseLayer] gradient L2 norm. */
  gradNorm: number[][];
  /** [record][denseLayer] relative update size ‖Δw‖/‖w‖. */
  updateRatio: number[][];
  /** [record][denseLayer] weight histogram counts. */
  weightHist: Float32Array[][];
  /** [record][hiddenLayer] fraction of dead (never-active) neurons. */
  dead: number[][];
  /** [record][hiddenLayer] fraction of saturated activations. */
  saturated: number[][];
}

export const HIST_BINS = 48;
export const HIST_RANGE = 3;
const MAX_RECORDS = 3000;

export interface GridTrace {
  res: number;
  /** Feature values per input node: [feature][res*res]. */
  inputs: Float32Array[];
  /** Hidden activations per layer: [layer] → flat [res*res, units]. */
  hidden: Float32Array[];
  /** Output (softmax probabilities or regression value): flat [res*res, outputs]. */
  output: Float32Array;
}

export class LabSession {
  readonly config: LabConfig;
  readonly task: Task;
  readonly classes: number;
  readonly outputs: number;
  train: Point[];
  test: Point[];
  readonly model: Sequential;
  readonly dense: Linear[];
  /** Index into model.layers whose output is each hidden layer's post-activation. */
  private readonly hiddenTraceIndex: number[];
  private readonly dropouts: Dropout[];
  optimizer!: Optimizer;
  /** Per hidden layer neuron mask (1 = active, 0 = ablated). */
  readonly ablation: Float32Array[];
  step = 0;
  epoch = 0;
  private cursor = 0;
  private order: number[] = [];
  private readonly rng: Rng;
  readonly history: History = {
    steps: [],
    epochs: [],
    trainLoss: [],
    testLoss: [],
    trainAcc: [],
    testAcc: [],
    gradNorm: [],
    updateRatio: [],
    weightHist: [],
    dead: [],
    saturated: [],
  };
  private lastGradNorm: number[] = [];
  private lastUpdateRatio: number[] = [];
  private gridCache: { res: number; key: string; x: Tensor; inputs: Float32Array[] } | null = null;

  constructor(config: LabConfig) {
    this.config = structuredClone(config);
    const ds = datasets2d.get(config.dataset);
    this.task = ds.task;
    this.classes = ds.classes;
    this.outputs = ds.task === "classification" ? ds.classes : 1;
    const split = makeDataset(config.dataset, config.points, config.noise, config.trainRatio, config.seed);
    this.train = split.train;
    this.test = split.test;
    this.rng = createRng(config.seed * 7919 + 1);

    const layers: LayerSpec[] = [];
    for (const h of config.hidden) {
      layers.push({ type: "dense", units: h.units }, { type: "activation", fn: h.activation }, { type: "dropout", p: config.dropout });
    }
    layers.push({ type: "dense", units: this.outputs });
    this.model = buildModel({ inputSize: Math.max(1, config.features.length), layers }, { rng: createRng(config.seed), init: config.init });
    this.dense = this.model.layers.filter((m): m is Linear => m instanceof Linear);
    this.dropouts = this.model.layers.filter((m): m is Dropout => m instanceof Dropout);
    this.hiddenTraceIndex = this.model.layers.flatMap((m, i) => (m instanceof Activation ? [i] : []));
    this.ablation = config.hidden.map((h) => new Float32Array(h.units).fill(1));
    this.setOptimizer(config.optimizer, config.hyper);
  }

  /** Swap optimizer or hyper-parameters without touching the weights. */
  setOptimizer(id: string, hyper: Record<string, number | boolean>): void {
    this.config.optimizer = id;
    this.config.hyper = { ...hyper };
    this.optimizer = optimizers.get(id).create(this.model.parameters(), hyper);
  }

  /** Live-tunable settings that don't require rebuilding the network. */
  setLive(patch: Partial<Pick<LabConfig, "batchSize" | "l1" | "l2" | "dropout">>): void {
    Object.assign(this.config, patch);
    if (patch.dropout !== undefined) for (const d of this.dropouts) d.p = patch.dropout;
  }

  addPoint(p: Point): void {
    this.train.push(p);
    this.gridCache = null;
  }

  toggleAblation(layer: number, unit: number): void {
    const m = this.ablation[layer];
    m[unit] = m[unit] ? 0 : 1;
  }

  isAblated(layer: number, unit: number): boolean {
    return this.ablation[layer]?.[unit] === 0;
  }

  /* ---------------------------------------------------------------- */

  featurize(points: readonly { x: number; y: number }[]): Tensor {
    const F = Math.max(1, this.config.features.length);
    const fns = this.config.features.map((id) => features.get(id).f);
    const data = new Float32Array(points.length * F);
    points.forEach((p, i) => fns.forEach((f, j) => (data[i * F + j] = f(p.x, p.y))));
    return new Tensor(data, [points.length, F]);
  }

  /** Forward pass with ablation masks applied; returns every layer output. */
  private trace(x: Tensor): Tensor[] {
    const outs: Tensor[] = [];
    let h = x;
    let hidden = 0;
    this.model.layers.forEach((layer, i) => {
      h = layer.forward(h);
      if (this.hiddenTraceIndex[hidden] === i) {
        const mask = this.ablation[hidden];
        if (mask.some((v) => v === 0)) h = mul(h, new Tensor(mask, [mask.length]));
        hidden += 1;
      }
      outs.push(h);
    });
    return outs;
  }

  private lossOf(pred: Tensor, points: readonly Point[]): Tensor {
    const loss = losses.get(this.config.loss);
    if (this.task === "classification") return loss.compute(pred, { classes: Int32Array.from(points, (p) => p.label) });
    return loss.compute(pred, { values: new Tensor(Float32Array.from(points, (p) => p.label), [points.length, 1]) });
  }

  trainStep(): number {
    if (!this.train.length) return NaN;
    if (this.cursor === 0 || this.order.length !== this.train.length) {
      this.order = this.train.map((_, i) => i);
      for (let i = this.order.length - 1; i > 0; i -= 1) {
        const j = this.rng.int(i + 1);
        [this.order[i], this.order[j]] = [this.order[j], this.order[i]];
      }
      this.cursor = 0;
    }
    const bs = Math.min(this.config.batchSize, this.train.length);
    const batch: Point[] = [];
    for (let i = 0; i < bs; i += 1) batch.push(this.train[this.order[(this.cursor + i) % this.order.length]]);
    this.cursor += bs;
    if (this.cursor >= this.order.length) {
      this.cursor = 0;
      this.epoch += 1;
    }

    this.model.train(true);
    this.optimizer.zeroGrad();
    const outs = this.trace(this.featurize(batch));
    const loss = this.lossOf(outs[outs.length - 1], batch);
    loss.backward();

    const { l1, l2 } = this.config;
    const before = this.dense.map((d) => d.weight.data.slice());
    this.lastGradNorm = this.dense.map((d) => {
      const w = d.weight;
      const g = w.grad!;
      let n = 0;
      for (let i = 0; i < g.length; i += 1) {
        if (l1 || l2) g[i] += l2 * w.data[i] + l1 * Math.sign(w.data[i]);
        n += g[i] * g[i];
      }
      return Math.sqrt(n);
    });
    this.optimizer.step();
    this.lastUpdateRatio = this.dense.map((d, k) => {
      let dn = 0;
      let wn = 0;
      const w = d.weight.data;
      for (let i = 0; i < w.length; i += 1) {
        dn += (w[i] - before[k][i]) ** 2;
        wn += w[i] * w[i];
      }
      return Math.sqrt(dn) / (Math.sqrt(wn) + 1e-12);
    });
    this.step += 1;
    return loss.item();
  }

  /** Loss and accuracy on a point set without recording a graph. */
  evaluate(points: readonly Point[]): { loss: number; acc: number } {
    if (!points.length) return { loss: NaN, acc: NaN };
    return noGrad(() => {
      this.model.eval();
      const outs = this.trace(this.featurize(points));
      const pred = outs[outs.length - 1];
      const loss = this.lossOf(pred, points).item();
      let acc = NaN;
      if (this.task === "classification") {
        let correct = 0;
        const C = this.outputs;
        points.forEach((p, i) => {
          let best = 0;
          for (let c = 1; c < C; c += 1) if (pred.data[i * C + c] > pred.data[i * C + best]) best = c;
          if (best === p.label) correct += 1;
        });
        acc = correct / points.length;
      }
      return { loss, acc };
    });
  }

  /** Append one metrics record (called once per animation frame while training). */
  record(): void {
    const h = this.history;
    if (h.steps.length && h.steps[h.steps.length - 1] === this.step) return;
    const tr = this.evaluate(this.train);
    const te = this.evaluate(this.test);
    h.steps.push(this.step);
    h.epochs.push(this.epoch);
    h.trainLoss.push(tr.loss);
    h.testLoss.push(te.loss);
    h.trainAcc.push(tr.acc);
    h.testAcc.push(te.acc);
    h.gradNorm.push(this.lastGradNorm.slice());
    h.updateRatio.push(this.lastUpdateRatio.slice());
    h.weightHist.push(this.dense.map((d) => histogram(d.weight.data)));
    const act = this.activationStats();
    h.dead.push(act.dead);
    h.saturated.push(act.saturated);
    if (h.steps.length > MAX_RECORDS) {
      for (const key of Object.keys(h) as (keyof History)[]) {
        const arr = h[key] as unknown[];
        h[key] = arr.filter((_, i) => i % 2 === 0) as never;
      }
    }
  }

  /**
   * Dead-neuron and saturation fractions per hidden layer, measured on the training set.
   * `flat` is the fraction of (not switched-off) neurons that give the same output for every point:
   * a layer that is all flat passes nothing on, so the network can only guess.
   */
  activationStats(): { dead: number[]; saturated: number[]; flat: number[]; values: Float32Array[] } {
    if (!this.train.length) return { dead: [], saturated: [], flat: [], values: [] };
    return noGrad(() => {
      this.model.eval();
      const outs = this.trace(this.featurize(this.train));
      const dead: number[] = [];
      const saturated: number[] = [];
      const flat: number[] = [];
      const values: Float32Array[] = [];
      this.hiddenTraceIndex.forEach((idx, l) => {
        const t = outs[idx];
        const units = t.shape[1];
        const n = t.shape[0];
        const fn = this.config.hidden[l].activation;
        let deadCount = 0;
        let sat = 0;
        let flatCount = 0;
        let active = 0;
        for (let u = 0; u < units; u += 1) {
          let alive = false;
          let lo = Infinity;
          let hi = -Infinity;
          for (let i = 0; i < n; i += 1) {
            const v = t.data[i * units + u];
            if (Math.abs(v) > 1e-6) alive = true;
            if (v < lo) lo = v;
            if (v > hi) hi = v;
            if ((fn === "tanh" && Math.abs(v) > 0.97) || (fn === "sigmoid" && (v < 0.03 || v > 0.97))) sat += 1;
          }
          if (!alive) deadCount += 1;
          if (!this.isAblated(l, u)) {
            active += 1;
            if (hi - lo < 1e-3) flatCount += 1;
          }
        }
        dead.push(deadCount / units);
        flat.push(active ? flatCount / active : 0);
        saturated.push(sat / (units * n));
        values.push(t.data);
      });
      return { dead, saturated, flat, values };
    });
  }

  /** Evaluate every input, hidden neuron and output over a res×res grid of the plane. */
  grid(res: number): GridTrace {
    const key = this.config.features.join(",");
    if (!this.gridCache || this.gridCache.res !== res || this.gridCache.key !== key) {
      const pts: { x: number; y: number }[] = [];
      for (let r = 0; r < res; r += 1)
        for (let c = 0; c < res; c += 1) pts.push({ x: -DOMAIN + ((c + 0.5) / res) * 2 * DOMAIN, y: DOMAIN - ((r + 0.5) / res) * 2 * DOMAIN });
      const x = this.featurize(pts);
      const F = x.shape[1];
      const inputs = this.config.features.map((_, j) => {
        const col = new Float32Array(res * res);
        for (let i = 0; i < res * res; i += 1) col[i] = x.data[i * F + j];
        return col;
      });
      this.gridCache = { res, key, x, inputs };
    }
    const cache = this.gridCache;
    return noGrad(() => {
      this.model.eval();
      const outs = this.trace(cache.x);
      const hidden = this.hiddenTraceIndex.map((i) => outs[i].data);
      let output = outs[outs.length - 1].data;
      if (this.task === "classification") {
        const C = this.outputs;
        const probs = new Float32Array(output.length);
        for (let i = 0; i < res * res; i += 1) {
          let max = -Infinity;
          for (let c = 0; c < C; c += 1) max = Math.max(max, output[i * C + c]);
          let s = 0;
          for (let c = 0; c < C; c += 1) s += probs[i * C + c] = Math.exp(output[i * C + c] - max);
          for (let c = 0; c < C; c += 1) probs[i * C + c] /= s;
        }
        output = probs;
      }
      return { res, inputs: cache.inputs, hidden, output };
    });
  }

  /** Predict one point (for hover readouts). */
  predict(x: number, y: number): Float32Array {
    return noGrad(() => {
      this.model.eval();
      const outs = this.trace(this.featurize([{ x, y }]));
      return outs[outs.length - 1].data;
    });
  }
}

function histogram(values: Float32Array): Float32Array {
  const bins = new Float32Array(HIST_BINS);
  for (let i = 0; i < values.length; i += 1) {
    const b = Math.floor(((values[i] + HIST_RANGE) / (2 * HIST_RANGE)) * HIST_BINS);
    bins[Math.max(0, Math.min(HIST_BINS - 1, b))] += 1;
  }
  for (let i = 0; i < HIST_BINS; i += 1) bins[i] /= values.length;
  return bins;
}
