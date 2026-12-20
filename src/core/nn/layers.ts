import {
  add,
  createRng,
  dropout,
  embedding,
  layerNorm,
  matmul,
  Tensor,
  type Rng,
} from "../tensor";
import { applyActivation } from "./activations";
import { initializers } from "./init";
import { Module } from "./module";

export class Linear extends Module {
  /** Weight stored as [in, out] so the forward pass is `x · W + b`. */
  readonly weight: Tensor;
  readonly bias: Tensor | null;

  constructor(
    readonly inFeatures: number,
    readonly outFeatures: number,
    options: { bias?: boolean; init?: string; rng?: Rng } = {},
  ) {
    super();
    const rng = options.rng ?? createRng();
    const w = new Float32Array(inFeatures * outFeatures);
    initializers.get(options.init ?? "xavier").fill(w, inFeatures, outFeatures, rng);
    this.weight = this.param("weight", new Tensor(w, [inFeatures, outFeatures]));
    this.bias = options.bias === false ? null : this.param("bias", Tensor.zeros([outFeatures]));
  }

  forward(x: Tensor): Tensor {
    const y = matmul(x, this.weight);
    return this.bias ? add(y, this.bias) : y;
  }

  describe() {
    return `Linear ${this.inFeatures}→${this.outFeatures}`;
  }
}

export class Activation extends Module {
  constructor(readonly fn: string) {
    super();
  }
  forward(x: Tensor): Tensor {
    return applyActivation(this.fn, x);
  }
  describe() {
    return this.fn;
  }
}

export class Dropout extends Module {
  constructor(
    public p: number,
    private readonly rng: Rng = createRng(7),
  ) {
    super();
  }
  forward(x: Tensor): Tensor {
    return this.training ? dropout(x, this.p, this.rng) : x;
  }
  describe() {
    return `Dropout ${this.p}`;
  }
}

export class LayerNorm extends Module {
  readonly gamma: Tensor;
  readonly beta: Tensor;
  constructor(readonly features: number) {
    super();
    this.gamma = this.param("gamma", Tensor.ones([features]));
    this.beta = this.param("beta", Tensor.zeros([features]));
  }
  forward(x: Tensor): Tensor {
    return layerNorm(x, this.gamma, this.beta);
  }
}

export class Embedding extends Module {
  readonly weight: Tensor;
  constructor(
    readonly vocab: number,
    readonly dim: number,
    rng: Rng = createRng(),
    std = 0.02,
  ) {
    super();
    const w = new Float32Array(vocab * dim);
    for (let i = 0; i < w.length; i += 1) w[i] = rng.normal() * std;
    this.weight = this.param("weight", new Tensor(w, [vocab, dim]));
  }
  forward(): Tensor {
    throw new Error("Use lookup(ids, shape) for embeddings.");
  }
  lookup(ids: ArrayLike<number>, shape: number[]): Tensor {
    return embedding(this.weight, ids, shape);
  }
}

export class Sequential extends Module {
  readonly layers: Module[];
  constructor(layers: Module[]) {
    super();
    this.layers = layers.map((layer, i) => this.child(String(i), layer));
  }
  forward(x: Tensor): Tensor {
    let h = x;
    for (const layer of this.layers) h = layer.forward(h);
    return h;
  }
  /** Forward pass returning every intermediate output (index i = output of layer i). */
  trace(x: Tensor): Tensor[] {
    const outputs: Tensor[] = [];
    let h = x;
    for (const layer of this.layers) {
      h = layer.forward(h);
      outputs.push(h);
    }
    return outputs;
  }
}
