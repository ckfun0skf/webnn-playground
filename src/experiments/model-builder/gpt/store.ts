import { create } from "zustand";
import { createJSONStorage, persist } from "zustand/middleware";
import type { FromWorker, TLConfig, TokenTrace, ToWorker } from "../../../training/gpt/protocol";

export const GPT_STEPS = ["goal", "text", "tokenizer", "model", "train", "run"] as const;
export type GptStepId = (typeof GPT_STEPS)[number];

export const MIN_TEXT = 300;
export const MAX_TEXT = 400_000;

export interface ModelShape {
  dim: number;
  layers: number;
  heads: number;
  context: number;
}

export interface GptTraining {
  steps: number;
  lr: number;
  batch: number;
}

interface GptState {
  step: GptStepId;
  textName: string;
  text: string;
  tokenizer: { id: string; vocabSize: number };
  shape: ModelShape;
  training: GptTraining;
  seed: number;

  /* Runtime (not saved). */
  status: "idle" | "loading" | "ready" | "running" | "error";
  error: string | null;
  /** Settings the worker's model was built with; differs from the current ones when stale. */
  builtWith: string | null;
  vocab: string[];
  params: number;
  trainTokens: number;
  progress: { steps: number[]; loss: number[]; valSteps: number[]; valLoss: number[]; step: number; tokensPerSec: number };
  samples: { step: number; text: string }[];
  flopsPerMs: number | null;
  run: { prompt: string; temperature: number; ids: number[]; promptLength: number; traces: TokenTrace[]; selected: number | null; writing: boolean };

  setStep(step: GptStepId): void;
  setText(name: string, text: string): void;
  setTokenizer(patch: Partial<GptState["tokenizer"]>): void;
  setShape(patch: Partial<ModelShape>): void;
  setTraining(patch: Partial<GptTraining>): void;
  setRun(patch: Partial<GptState["run"]>): void;
}

const safeStorage = createJSONStorage(() => ({
  getItem: (k: string) => localStorage.getItem(k),
  setItem: (k: string, v: string) => {
    try {
      localStorage.setItem(k, v);
    } catch {
      localStorage.removeItem(k);
    }
  },
  removeItem: (k: string) => localStorage.removeItem(k),
}));

const emptyProgress = () => ({ steps: [], loss: [], valSteps: [], valLoss: [], step: 0, tokensPerSec: 0 });

export const useGpt = create<GptState>()(
  persist(
    (set, get) => ({
      step: "goal",
      textName: "",
      text: "",
      tokenizer: { id: "bpe", vocabSize: 256 },
      shape: { dim: 32, layers: 2, heads: 4, context: 48 },
      training: { steps: 1500, lr: 0.004, batch: 12 },
      seed: 1,
      status: "idle",
      error: null,
      builtWith: null,
      vocab: [],
      params: 0,
      trainTokens: 0,
      progress: emptyProgress(),
      samples: [],
      flopsPerMs: null,
      run: { prompt: "", temperature: 0.8, ids: [], promptLength: 0, traces: [], selected: null, writing: false },

      setStep: (step) => set({ step }),
      setText: (textName, text) => set({ textName, text: text.slice(0, MAX_TEXT), step: get().step === "goal" ? "text" : get().step }),
      setTokenizer: (patch) => set((s) => ({ tokenizer: { ...s.tokenizer, ...patch } })),
      setShape: (patch) => set((s) => ({ shape: { ...s.shape, ...patch } })),
      setTraining: (patch) => {
        set((s) => ({ training: { ...s.training, ...patch } }));
        const { steps, lr, batch } = get().training;
        if (get().builtWith) gptClient.send({ type: "set", patch: { steps, lr, batch } });
      },
      setRun: (patch) => set((s) => ({ run: { ...s.run, ...patch } })),
    }),
    {
      name: "webnn-playground/gpt-builder",
      version: 1,
      storage: safeStorage,
      partialize: (s) => ({
        step: s.step === "train" || s.step === "run" ? "model" : s.step,
        textName: s.textName,
        text: s.text,
        tokenizer: s.tokenizer,
        shape: s.shape,
        training: s.training,
        seed: s.seed,
      }),
    },
  ),
);

/** Fingerprint of everything that defines the model; training restarts when it changes. */
export function modelKey(s: Pick<GptState, "text" | "tokenizer" | "shape" | "seed">): string {
  return JSON.stringify([s.text.length, hash(s.text), s.tokenizer, s.shape, s.seed]);
}

export function hash(text: string): number {
  let h = 2166136261;
  for (let i = 0; i < text.length; i += 1) h = Math.imul(h ^ text.charCodeAt(i), 16777619);
  return h >>> 0;
}

export function configOf(s: GptState): TLConfig {
  return {
    corpus: "custom",
    customText: "",
    ...s.shape,
    batch: s.training.batch,
    lr: s.training.lr,
    dropout: 0,
    schedule: "warmup-cosine",
    steps: s.training.steps,
    seed: s.seed,
    tokenizer: s.tokenizer.id,
    vocabSize: s.tokenizer.vocabSize,
  };
}

/* ------------------------------------------------------------------ */
/* Worker client (the Transformer Lab's trainer, shared)               */
/* ------------------------------------------------------------------ */

let worker: Worker | null = null;
let requestId = 0;
let pendingTrace = 0;
const exports = new Map<number, (r: { weights: Record<string, { shape: number[]; data: number[] }>; vocab: string[]; step: number }) => void>();

export const gptClient = {
  ensure() {
    if (worker) return;
    worker = new Worker(new URL("../../../training/gpt/trainer.worker.ts", import.meta.url), { type: "module", name: "gpt-builder" });
    worker.onmessage = (e: MessageEvent<FromWorker>) => handle(e.data);
    worker.onerror = (e) => useGpt.setState({ status: "error", error: e.message || "The training worker stopped." });
  },
  send(m: ToWorker) {
    this.ensure();
    worker!.postMessage(m);
  },
  benchmark() {
    this.send({ type: "benchmark", id: ++requestId });
  },
  /** Builds a fresh model from the current settings. */
  build() {
    const s = useGpt.getState();
    useGpt.setState({
      status: "loading",
      error: null,
      builtWith: modelKey(s),
      progress: emptyProgress(),
      samples: [],
      run: { ...s.run, ids: [], promptLength: 0, traces: [], selected: null, writing: false },
    });
    this.send({ type: "init", config: configOf(s), text: s.text });
  },
  /** The trained weights, for saving. */
  exportWeights(): Promise<{ weights: Record<string, { shape: number[]; data: number[] }>; vocab: string[]; step: number }> {
    const id = ++requestId;
    return new Promise((resolve) => {
      exports.set(id, resolve);
      this.send({ type: "export", id });
    });
  },
  /** Restores a saved model: same text, tokenizer and shape, with its trained weights. */
  restore(saved: { config: TLConfig; text: string; textName: string; weights: Record<string, { shape: number[]; data: number[] }>; steps: number }) {
    const c = saved.config;
    useGpt.setState((s) => ({
      text: saved.text,
      textName: saved.textName,
      tokenizer: { id: c.tokenizer ?? "char", vocabSize: c.vocabSize ?? s.tokenizer.vocabSize },
      shape: { dim: c.dim, layers: c.layers, heads: c.heads, context: c.context },
      training: { steps: Math.max(c.steps, saved.steps), lr: c.lr, batch: c.batch },
      seed: c.seed,
    }));
    const s = useGpt.getState();
    useGpt.setState({
      status: "loading",
      error: null,
      builtWith: modelKey(s),
      progress: { ...emptyProgress(), step: saved.steps },
      samples: [],
      run: { ...s.run, ids: [], promptLength: 0, traces: [], selected: null, writing: false },
      step: "run",
    });
    this.send({ type: "init", config: configOf(s), text: s.text, weights: saved.weights, step: saved.steps });
  },
  play() {
    this.send({ type: "play" });
    useGpt.setState({ status: "running" });
  },
  pause() {
    this.send({ type: "pause" });
  },
  /** Asks for the next token with a full trace; continues from the ids written so far. */
  next(prompt?: string) {
    const s = useGpt.getState();
    pendingTrace = ++requestId;
    this.send({ type: "trace", id: pendingTrace, ids: s.run.ids, prompt, temperature: s.run.temperature });
  },
  stop() {
    worker?.terminate();
    worker = null;
    useGpt.setState({ status: "idle", builtWith: null });
  },
};

function handle(m: FromWorker) {
  const s = useGpt.getState();
  switch (m.type) {
    case "ready":
      useGpt.setState({ status: "ready", vocab: m.vocab, params: m.params, trainTokens: m.trainTokens });
      break;
    case "progress": {
      const p = { ...s.progress, step: m.step, tokensPerSec: m.tokensPerSec };
      if (Number.isFinite(m.loss) && m.step !== p.steps.at(-1)) {
        p.steps = [...p.steps, m.step];
        p.loss = [...p.loss, m.loss];
      }
      if (m.valLoss !== null && m.step !== p.valSteps.at(-1) && (m.step === 0 || m.valLoss !== p.valLoss.at(-1))) {
        p.valSteps = [...p.valSteps, m.step];
        p.valLoss = [...p.valLoss, m.valLoss];
      }
      useGpt.setState({ progress: p, status: m.running ? "running" : "ready" });
      break;
    }
    case "sample":
      useGpt.setState({ samples: [{ step: m.step, text: m.text }, ...s.samples].slice(0, 4) });
      break;
    case "benchmark":
      useGpt.setState({ flopsPerMs: m.flopsPerMs });
      break;
    case "traced": {
      if (m.id !== pendingTrace) break;
      const run = s.run;
      const first = run.ids.length === 0;
      const traces = [...run.traces, m.trace];
      useGpt.setState({
        run: { ...run, ids: m.ids, promptLength: first ? m.ids.length - 1 : run.promptLength, traces, selected: traces.length - 1 },
      });
      break;
    }
    case "exported":
      exports.get(m.id)?.(m);
      exports.delete(m.id);
      break;
    case "error":
      useGpt.setState({ status: "error", error: m.message, run: { ...s.run, writing: false } });
      break;
  }
}
