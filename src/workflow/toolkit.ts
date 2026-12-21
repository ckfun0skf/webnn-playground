import * as ops from "../core/tensor/ops";
import { Tensor, createRng, noGrad, type Rng, type Shape } from "../core/tensor";
import { activations, applyActivation, initializers } from "../core/nn";
import { CausalSelfAttention, Dropout, Embedding, LayerNorm, Linear, Module, TransformerBlock } from "../core/nn";
import { decode, encodeInto, prepare } from "../data/table";
import { tokenizers, type Tokenizer } from "../data/text";

/*
 * `nn`: what a component computes with. Every tensor operation records how to pass slopes back
 * (autograd), so a component that computes with these gets backpropagation without writing it.
 * Weights made with `param` (or layers registered with `use`) belong to the component: the
 * optimizer trains them, neuroevolution mutates them, and the Lab shows how many there are.
 */

export type Ops = typeof ops;

export interface Toolkit extends Ops {
  Tensor: typeof Tensor;
  /** Seeded random numbers: the same workflow starts from the same weights. */
  rng: Rng;
  tensor(data: ArrayLike<number>, shape: Shape): Tensor;
  zeros(shape: Shape): Tensor;
  /**
   * A weight that learns. `init`: an initializer id ("xavier", "he", "zeros", …) or the standard
   * deviation of a normal start.
   */
  param(shape: Shape, init?: string | number): Tensor;
  /** Registers a ready-made layer's weights as this component's, and returns it. */
  use<M extends Module>(layer: M): M;
  /** Applies an activation function by id ("relu", "tanh", "gelu", "sigmoid", …). */
  act(id: string, x: Tensor): Tensor;
  activationIds: string[];
  /** Ready-made layers (construct, then pass to `use`). */
  layers: {
    Linear: typeof Linear;
    LayerNorm: typeof LayerNorm;
    Embedding: typeof Embedding;
    Dropout: typeof Dropout;
    CausalSelfAttention: typeof CausalSelfAttention;
    TransformerBlock: typeof TransformerBlock;
  };
  /** Runs without recording slopes. */
  noGrad: typeof noGrad;
  /** Tokenizers built from a text: "char", "word" or "bpe" (subwords, the way GPT splits text). */
  text: { build(method: string, corpus: string, vocabSize: number): Tokenizer; methods: { id: string; label: string; hint: string }[] };
  /** Example tables: turn rows into numbers a network reads, and its outputs back into answers. */
  table: { prepare: typeof prepare; encodeInto: typeof encodeInto; decode: typeof decode };
}

/** A toolkit for one component: the weights it makes are collected in `params`. */
export function createToolkit(seed: number): { nn: Toolkit; params: Tensor[]; modules: Module[] } {
  const params: Tensor[] = [];
  const modules: Module[] = [];
  const rng = createRng(seed);
  const nn: Toolkit = {
    ...ops,
    Tensor,
    rng,
    tensor: (data, shape) => new Tensor(Float32Array.from(data), shape),
    zeros: (shape) => Tensor.zeros(shape),
    param(shape, init = "xavier") {
      const size = shape.reduce((a, b) => a * b, 1);
      const w = new Float32Array(size);
      if (typeof init === "number") for (let i = 0; i < size; i += 1) w[i] = rng.normal() * init;
      else if (shape.length < 2 && init !== "zeros") w.fill(0);
      else initializers.get(init).fill(w, shape[0], shape[shape.length - 1], rng);
      const t = new Tensor(w, shape, true);
      t.name = `w${params.length}`;
      params.push(t);
      return t;
    },
    use(layer) {
      modules.push(layer);
      params.push(...layer.parameters());
      return layer;
    },
    act: (id, x) => applyActivation(id, x),
    activationIds: activations.list().map((a) => a.id),
    layers: { Linear, LayerNorm, Embedding, Dropout, CausalSelfAttention, TransformerBlock },
    noGrad,
    text: {
      build: (method, corpus, vocabSize) => tokenizers.get(method).build(corpus, { vocabSize }),
      methods: tokenizers.list().map((t) => ({ id: t.id, label: t.label, hint: t.hint })),
    },
    table: { prepare, encodeInto, decode },
  };
  return { nn, params, modules };
}
