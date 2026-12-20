export interface TLConfig {
  corpus: string;
  customText: string;
  layers: number;
  heads: number;
  dim: number;
  context: number;
  batch: number;
  lr: number;
  dropout: number;
  schedule: string;
  steps: number;
  seed: number;
  /** Tokenizer id from the registry (default: characters) and its target vocabulary size. */
  tokenizer?: string;
  vocabSize?: number;
}

/** Everything inside the network while it picks one next token (last position only). */
export interface TokenTrace {
  /** Tokens the network can see (its context window). */
  context: string[];
  /** Input vector at the last position: token + position embedding [D]. */
  embedding: Float32Array;
  /** Per layer: how the last position attends to each context token [heads × T]. */
  attention: Float32Array[];
  /** Per layer: MLP neuron activations at the last position [4D]. */
  hidden: Float32Array[];
  /** Per layer: residual stream after the block [D]. */
  residual: Float32Array[];
  /** Most likely next tokens. */
  top: { token: string; p: number }[];
  chosen: string;
  chosenP: number;
  heads: number;
}

/** Approximate floating-point operations for one training step (forward + backward). */
export function trainStepFlops(c: Pick<TLConfig, "layers" | "dim" | "context" | "batch">, vocab: number): number {
  const perToken = c.layers * (24 * c.dim * c.dim + 4 * c.context * c.dim) + 2 * c.dim * vocab;
  return 3 * perToken * c.batch * c.context;
}

export type ToWorker =
  | { type: "init"; config: TLConfig; text: string; weights?: Record<string, { shape: number[]; data: number[] }>; step?: number }
  | { type: "export"; id: number }
  | { type: "play" }
  | { type: "pause" }
  | { type: "set"; patch: Partial<Pick<TLConfig, "lr" | "steps" | "batch" | "schedule">> }
  | { type: "probe"; id: number; text: string }
  | { type: "generate"; id: number; prompt: string; length: number; temperature: number }
  | { type: "benchmark"; id: number }
  | { type: "trace"; id: number; ids: number[]; prompt?: string; temperature: number };

export interface ProbeResult {
  id: number;
  tokens: string[];
  /** Per layer: attention probabilities [heads, T, T]. */
  attention: Float32Array[];
  heads: number;
  /** Next-token distribution after each position: [T, V]. */
  probs: Float32Array;
  /** Token embeddings projected on their top-2 principal components: [V, 2]. */
  embedding: Float32Array;
  vocab: string[];
}

export type FromWorker =
  | { type: "ready"; vocab: string[]; params: number; trainTokens: number }
  | { type: "progress"; step: number; loss: number; valLoss: number | null; tokensPerSec: number; lr: number; running: boolean }
  | ({ type: "probe" } & ProbeResult)
  | { type: "generated"; id: number; text: string }
  | { type: "sample"; step: number; text: string }
  | { type: "benchmark"; id: number; flopsPerMs: number }
  | { type: "traced"; id: number; ids: number[]; trace: TokenTrace }
  | { type: "exported"; id: number; weights: Record<string, { shape: number[]; data: number[] }>; vocab: string[]; step: number }
  | { type: "error"; message: string };
