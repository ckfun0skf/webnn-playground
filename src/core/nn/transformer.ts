import {
  add,
  causalMask,
  createRng,
  matmul,
  mulScalar,
  permute,
  reshape,
  softmax,
  Tensor,
  type Rng,
} from "../tensor";
import { applyActivation } from "./activations";
import { Dropout, Embedding, LayerNorm, Linear } from "./layers";
import { Module } from "./module";

/** Causal multi-head self-attention over [B, T, D]. */
export class CausalSelfAttention extends Module {
  readonly q: Linear;
  readonly k: Linear;
  readonly v: Linear;
  readonly proj: Linear;
  /** Last attention probabilities [B, H, T, T], captured when `capture` is true. */
  lastAttention: Tensor | null = null;
  capture = false;

  constructor(
    readonly dim: number,
    readonly heads: number,
    rng: Rng,
  ) {
    super();
    if (dim % heads !== 0) throw new Error("Model dimension must be divisible by head count.");
    this.q = this.child("q", new Linear(dim, dim, { rng }));
    this.k = this.child("k", new Linear(dim, dim, { rng }));
    this.v = this.child("v", new Linear(dim, dim, { rng }));
    this.proj = this.child("proj", new Linear(dim, dim, { rng }));
  }

  forward(x: Tensor): Tensor {
    const [B, T, D] = x.shape;
    const H = this.heads;
    const hd = D / H;
    const split = (t: Tensor) => permute(reshape(t, [B, T, H, hd]), [0, 2, 1, 3]); // [B,H,T,hd]
    const q = split(this.q.forward(x));
    const k = split(this.k.forward(x));
    const v = split(this.v.forward(x));
    const scores = mulScalar(matmul(q, permute(k, [0, 1, 3, 2])), 1 / Math.sqrt(hd)); // [B,H,T,T]
    const att = softmax(causalMask(scores));
    if (this.capture) this.lastAttention = att;
    const y = permute(matmul(att, v), [0, 2, 1, 3]); // [B,T,H,hd]
    return this.proj.forward(reshape(y, [B, T, D]));
  }
}

export class TransformerBlock extends Module {
  readonly ln1: LayerNorm;
  readonly attn: CausalSelfAttention;
  readonly ln2: LayerNorm;
  readonly fc: Linear;
  readonly out: Linear;
  readonly drop: Dropout;
  /** Captured with the attention (see `GPT.setCapture`): MLP neuron activations and block output. */
  lastHidden: Tensor | null = null;
  lastOut: Tensor | null = null;

  constructor(dim: number, heads: number, rng: Rng, dropoutP = 0) {
    super();
    this.ln1 = this.child("ln1", new LayerNorm(dim));
    this.attn = this.child("attn", new CausalSelfAttention(dim, heads, rng));
    this.ln2 = this.child("ln2", new LayerNorm(dim));
    this.fc = this.child("fc", new Linear(dim, dim * 4, { rng }));
    this.out = this.child("out", new Linear(dim * 4, dim, { rng }));
    this.drop = this.child("drop", new Dropout(dropoutP, rng));
  }

  forward(x: Tensor): Tensor {
    const h = add(x, this.drop.forward(this.attn.forward(this.ln1.forward(x))));
    const hidden = applyActivation("gelu", this.fc.forward(this.ln2.forward(h)));
    const out = add(h, this.drop.forward(this.out.forward(hidden)));
    if (this.attn.capture) {
      this.lastHidden = hidden;
      this.lastOut = out;
    }
    return out;
  }
}

export interface GPTConfig {
  vocabSize: number;
  contextLength: number;
  dim: number;
  heads: number;
  layers: number;
  dropout: number;
  seed: number;
}

/** Decoder-only transformer language model. */
export class GPT extends Module {
  readonly tokenEmbedding: Embedding;
  readonly positionEmbedding: Embedding;
  readonly blocks: TransformerBlock[];
  readonly lnFinal: LayerNorm;
  readonly head: Linear;
  /** Captured input to the first block (token + position embedding). */
  lastEmbedding: Tensor | null = null;
  capture = false;

  constructor(readonly config: GPTConfig) {
    super();
    const rng = createRng(config.seed);
    this.tokenEmbedding = this.child("tok", new Embedding(config.vocabSize, config.dim, rng));
    this.positionEmbedding = this.child("pos", new Embedding(config.contextLength, config.dim, rng));
    this.blocks = Array.from({ length: config.layers }, (_, i) =>
      this.child(`block${i}`, new TransformerBlock(config.dim, config.heads, rng, config.dropout)),
    );
    this.lnFinal = this.child("lnf", new LayerNorm(config.dim));
    this.head = this.child("head", new Linear(config.dim, config.vocabSize, { rng }));
  }

  forward(): Tensor {
    throw new Error("Use logits(ids, B, T).");
  }

  /** ids: flat [B*T] token ids → logits [B, T, V]. */
  logits(ids: ArrayLike<number>, B: number, T: number): Tensor {
    const positions = new Int32Array(B * T);
    for (let b = 0; b < B; b += 1) for (let t = 0; t < T; t += 1) positions[b * T + t] = t;
    let x = add(this.tokenEmbedding.lookup(ids, [B, T]), this.positionEmbedding.lookup(positions, [B, T]));
    if (this.capture) this.lastEmbedding = x;
    for (const block of this.blocks) x = block.forward(x);
    return this.head.forward(this.lnFinal.forward(x));
  }

  setCapture(on: boolean): void {
    this.capture = on;
    if (!on) this.lastEmbedding = null;
    for (const block of this.blocks) {
      block.attn.capture = on;
      if (!on) block.attn.lastAttention = block.lastHidden = block.lastOut = null;
    }
  }
}
