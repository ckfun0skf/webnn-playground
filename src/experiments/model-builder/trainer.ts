import { buildModel, type LayerSpec, type Sequential } from "../../core/nn";
import { optimizers, type Optimizer } from "../../core/optim";
import { losses } from "../../core/loss";
import { defaultsOf } from "../../core/registry";
import { createRng, noGrad, Tensor, type Rng } from "../../core/tensor";
import { decode, encodeInto, type Encoding, type Prediction, type Prepared } from "../../data/table";

export interface HiddenLayer {
  units: number;
  activation: string;
}

export interface TrainSettings {
  hidden: HiddenLayer[];
  optimizer: string;
  learningRate: number;
  batchSize: number;
  /** Share of examples held back to check the network on data it never trained on. */
  holdout: number;
  seed: number;
}

export interface Scores {
  loss: number;
  /** Share of correct answers (classification). */
  accuracy: number;
  /** Mean absolute error in the output's own units, per output column (regression). */
  meanError: number[];
}

export interface EpochRecord {
  epoch: number;
  train: Scores;
  test: Scores;
}

/** Deterministic shuffle of example indices into training and held-back sets. */
export function split(n: number, holdout: number, seed: number): { train: number[]; test: number[] } {
  const rng = createRng(seed);
  const order = Array.from({ length: n }, (_, i) => i);
  for (let i = n - 1; i > 0; i -= 1) {
    const j = rng.int(i + 1);
    [order[i], order[j]] = [order[j], order[i]];
  }
  // Keep at least one example on each side when there are two or more.
  const nTest = n < 2 || holdout <= 0 ? 0 : Math.min(n - 1, Math.max(1, Math.round(n * holdout)));
  return { test: order.slice(0, nTest), train: order.slice(nTest) };
}

/** A sensible default network for a dataset of this size and shape. */
export function recommendHidden(enc: Pick<Encoding, "inDim" | "outDim">, n: number): HiddenLayer[] {
  const width = Math.min(32, Math.max(6, 2 ** Math.ceil(Math.log2(Math.max(enc.inDim, enc.outDim) * 2 + 2))));
  if (n < 60) return [{ units: Math.min(width, 8), activation: "tanh" }];
  return [
    { units: width, activation: "relu" },
    { units: Math.max(4, width / 2), activation: "relu" },
  ];
}

/**
 * Trains a dense network on a prepared table. Lives on the main thread: tabular datasets are
 * small, and the UI calls `run` with a time budget each animation frame.
 */
export class TabularTrainer {
  readonly model: Sequential;
  readonly train: number[];
  readonly test: number[];
  readonly history: EpochRecord[] = [];
  epoch = 0;
  private optimizer: Optimizer;
  private readonly rng: Rng;
  private order: number[] = [];
  private cursor = 0;

  constructor(
    readonly data: Prepared,
    readonly settings: TrainSettings,
  ) {
    const layers: LayerSpec[] = [
      ...settings.hidden.flatMap((h) => [
        { type: "dense", units: h.units },
        { type: "activation", fn: h.activation },
      ]),
      { type: "dense", units: data.outDim },
    ];
    this.rng = createRng(settings.seed);
    const init = settings.hidden.some((h) => h.activation === "relu") ? "he" : "xavier";
    this.model = buildModel({ inputSize: Math.max(1, data.inDim), layers }, { rng: this.rng, init });
    ({ train: this.train, test: this.test } = split(data.n, settings.holdout, settings.seed));
    const desc = optimizers.get(settings.optimizer);
    this.optimizer = desc.create(this.model.parameters(), { ...defaultsOf(desc.hyper), lr: settings.learningRate });
  }

  get parameterCount(): number {
    return this.model.parameterCount();
  }

  setLearningRate(lr: number): void {
    this.optimizer.lr = lr;
  }

  private batch(indices: readonly number[]): { x: Tensor; classes: Int32Array; values: Float32Array } {
    const { inDim, outDim } = this.data;
    const x = new Float32Array(indices.length * inDim);
    const classes = new Int32Array(this.data.task === "classification" ? indices.length : 0);
    const values = new Float32Array(this.data.task === "regression" ? indices.length * outDim : 0);
    indices.forEach((idx, i) => {
      x.set(this.data.x.subarray(idx * inDim, (idx + 1) * inDim), i * inDim);
      if (classes.length) classes[i] = this.data.yClass[idx];
      else values.set(this.data.yValue.subarray(idx * outDim, (idx + 1) * outDim), i * outDim);
    });
    return { x: new Tensor(x, [indices.length, inDim]), classes, values };
  }

  private loss(pred: Tensor, b: { classes: Int32Array; values: Float32Array }): Tensor {
    if (this.data.task === "classification") return losses.get("cross-entropy").compute(pred, { classes: b.classes });
    return losses.get("mse").compute(pred, { values: new Tensor(b.values, [b.values.length / this.data.outDim, this.data.outDim]) });
  }

  /** One mini-batch update. Returns true when it completed an epoch. */
  step(): boolean {
    if (!this.train.length) return false;
    if (this.cursor === 0) {
      this.order = [...this.train];
      for (let i = this.order.length - 1; i > 0; i -= 1) {
        const j = this.rng.int(i + 1);
        [this.order[i], this.order[j]] = [this.order[j], this.order[i]];
      }
    }
    const indices = this.order.slice(this.cursor, this.cursor + Math.max(1, this.settings.batchSize));
    this.cursor += indices.length;
    const b = this.batch(indices);
    this.model.train(true);
    this.optimizer.zeroGrad();
    const loss = this.loss(this.model.forward(b.x), b);
    loss.backward();
    this.optimizer.step();
    if (this.cursor >= this.order.length) {
      this.cursor = 0;
      this.epoch += 1;
      return true;
    }
    return false;
  }

  /** Trains for up to `budgetMs`, stopping at `maxEpoch`. Records scores after each epoch. */
  run(budgetMs: number, maxEpoch: number): void {
    const start = performance.now();
    while (this.epoch < maxEpoch && performance.now() - start < budgetMs) {
      if (this.step()) this.record();
      if (!this.train.length) break;
    }
  }

  record(): EpochRecord {
    const rec = { epoch: this.epoch, train: this.score(this.train), test: this.score(this.test) };
    this.history.push(rec);
    return rec;
  }

  /** Raw network outputs for a set of example indices. */
  outputs(indices: readonly number[]): Float32Array {
    if (!indices.length) return new Float32Array(0);
    return noGrad(() => {
      this.model.eval();
      return this.model.forward(this.batch(indices).x).data;
    });
  }

  score(indices: readonly number[]): Scores {
    const empty = { loss: NaN, accuracy: NaN, meanError: [] };
    if (!indices.length) return empty;
    return noGrad(() => {
      this.model.eval();
      const b = this.batch(indices);
      const pred = this.model.forward(b.x);
      const loss = this.loss(pred, b).item();
      const { outDim } = this.data;
      if (this.data.task === "classification") {
        let correct = 0;
        for (let i = 0; i < indices.length; i += 1) {
          let best = 0;
          for (let c = 1; c < outDim; c += 1) if (pred.data[i * outDim + c] > pred.data[i * outDim + best]) best = c;
          if (best === b.classes[i]) correct += 1;
        }
        return { loss, accuracy: correct / indices.length, meanError: [] };
      }
      const target = this.data.target.kind === "number" ? this.data.target.columns : [];
      const meanError = target.map((t, j) => {
        let e = 0;
        for (let i = 0; i < indices.length; i += 1) e += Math.abs(pred.data[i * outDim + j] - b.values[i * outDim + j]);
        return (e / indices.length) * t.std;
      });
      return { loss, accuracy: NaN, meanError };
    });
  }

  /** Prediction for one table row; null when an input cannot be read. */
  predictRow(row: readonly string[]): Prediction | null {
    const x = new Float32Array(this.data.inDim);
    if (!encodeInto(this.data, row, x)) return null;
    return noGrad(() => {
      this.model.eval();
      return decode(this.data, this.model.forward(new Tensor(x, [1, this.data.inDim])).data);
    });
  }

  /** Confusion counts [actual][predicted] on a set of examples (classification). */
  confusion(indices: readonly number[]): number[][] {
    const C = this.data.outDim;
    const m = Array.from({ length: C }, () => new Array<number>(C).fill(0));
    const out = this.outputs(indices);
    indices.forEach((idx, i) => {
      let best = 0;
      for (let c = 1; c < C; c += 1) if (out[i * C + c] > out[i * C + best]) best = c;
      m[this.data.yClass[idx]][best] += 1;
    });
    return m;
  }

  /** Everything needed to use the model elsewhere: encoders plus weights. */
  export(name: string): object {
    const { task, features, target, inDim, outDim } = this.data;
    return {
      format: "webnn-playground/tabular-model",
      version: 1,
      name,
      encoding: { task, features, target, inDim, outDim },
      hidden: this.settings.hidden,
      weights: this.model.stateDict(),
    };
  }
}
