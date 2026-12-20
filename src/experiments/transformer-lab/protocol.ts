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
}

export type ToWorker =
  | { type: "init"; config: TLConfig; text: string }
  | { type: "play" }
  | { type: "pause" }
  | { type: "set"; patch: Partial<Pick<TLConfig, "lr" | "steps" | "batch" | "schedule">> }
  | { type: "probe"; id: number; text: string }
  | { type: "generate"; id: number; prompt: string; length: number; temperature: number };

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
  | { type: "error"; message: string };
