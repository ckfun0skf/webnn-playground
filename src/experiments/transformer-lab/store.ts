import { create } from "zustand";
import { corpora } from "../../data/text";
import type { FromWorker, ProbeResult, TLConfig, ToWorker } from "../../training/gpt/protocol";

export const DEFAULT_TL: TLConfig = {
  corpus: "rhymes",
  customText: "",
  layers: 2,
  heads: 4,
  dim: 32,
  context: 32,
  batch: 12,
  lr: 0.004,
  dropout: 0,
  schedule: "warmup-cosine",
  steps: 3000,
  seed: 1,
};

const KEY = "webnn-playground:transformer:config";

function load(): TLConfig {
  try {
    const c = { ...DEFAULT_TL, ...JSON.parse(localStorage.getItem(KEY) ?? "{}") };
    if (c.corpus !== "custom" && !corpora.has(c.corpus)) c.corpus = DEFAULT_TL.corpus;
    return c;
  } catch {
    return DEFAULT_TL;
  }
}

export function corpusText(c: TLConfig): string {
  return c.corpus === "custom" ? c.customText : corpora.get(c.corpus).generate();
}

export interface TLState {
  config: TLConfig;
  status: "loading" | "ready" | "running" | "error";
  error: string | null;
  vocab: string[];
  params: number;
  trainTokens: number;
  steps: number[];
  loss: number[];
  valSteps: number[];
  valLoss: number[];
  step: number;
  tokensPerSec: number;
  lr: number;
  samples: { step: number; text: string }[];
  probe: ProbeResult | null;
  prompt: string;
  selectedLayer: number;
  selectedHead: number;
  selectedPos: number | null;
  temperature: number;
  continuation: string;
  generating: boolean;
  set(patch: Partial<TLConfig>, structural: boolean): void;
  setUi(patch: Partial<Pick<TLState, "prompt" | "selectedLayer" | "selectedHead" | "selectedPos" | "temperature">>): void;
}

export const useTL = create<TLState>((set) => ({
  config: load(),
  status: "loading",
  error: null,
  vocab: [],
  params: 0,
  trainTokens: 0,
  steps: [],
  loss: [],
  valSteps: [],
  valLoss: [],
  step: 0,
  tokensPerSec: 0,
  lr: 0,
  samples: [],
  probe: null,
  prompt: "",
  selectedLayer: 0,
  selectedHead: 0,
  selectedPos: null,
  temperature: 0.8,
  continuation: "",
  generating: false,
  set: (patch, structural) => {
    set((s) => {
      const config = { ...s.config, ...patch };
      localStorage.setItem(KEY, JSON.stringify(config));
      return { config };
    });
    if (structural) client.init();
    else client.send({ type: "set", patch: patch as Partial<Pick<TLConfig, "lr" | "steps" | "batch" | "schedule">> });
  },
  setUi: (patch) => set(patch),
}));

/* ------------------------------------------------------------------ */
/* Worker client                                                       */
/* ------------------------------------------------------------------ */

let worker: Worker | null = null;
let probeId = 0;
let lastProbeAt = 0;

export const client = {
  start() {
    if (worker) return;
    worker = new Worker(new URL("../../training/gpt/trainer.worker.ts", import.meta.url), { type: "module", name: "transformer-trainer" });
    worker.onmessage = (e: MessageEvent<FromWorker>) => handle(e.data);
    worker.onerror = (e) => useTL.setState({ status: "error", error: e.message || "Worker failed" });
    this.init();
  },
  stop() {
    worker?.terminate();
    worker = null;
  },
  send(m: ToWorker) {
    worker?.postMessage(m);
  },
  init() {
    const s = useTL.getState();
    const text = corpusText(s.config);
    const prompt = s.config.corpus === "custom" ? text.slice(0, 24) : corpora.get(s.config.corpus).probe;
    useTL.setState({
      status: "loading",
      error: null,
      steps: [],
      loss: [],
      valSteps: [],
      valLoss: [],
      step: 0,
      samples: [],
      probe: null,
      prompt,
      selectedPos: null,
      continuation: "",
      selectedLayer: Math.min(s.selectedLayer, s.config.layers - 1),
      selectedHead: Math.min(s.selectedHead, s.config.heads - 1),
    });
    this.send({ type: "init", config: s.config, text });
  },
  play() {
    this.send({ type: "play" });
    useTL.setState({ status: "running" });
  },
  pause() {
    this.send({ type: "pause" });
  },
  probe(text = useTL.getState().prompt) {
    lastProbeAt = performance.now();
    this.send({ type: "probe", id: ++probeId, text });
  },
  generate() {
    const s = useTL.getState();
    useTL.setState({ generating: true });
    this.send({ type: "generate", id: ++probeId, prompt: s.prompt, length: 120, temperature: s.temperature });
  },
};

function handle(m: FromWorker) {
  const s = useTL.getState();
  switch (m.type) {
    case "ready":
      useTL.setState({ status: "ready", vocab: m.vocab, params: m.params, trainTokens: m.trainTokens });
      client.probe();
      break;
    case "progress": {
      const patch: Partial<TLState> = { step: m.step, tokensPerSec: m.tokensPerSec, lr: m.lr, status: m.running ? "running" : "ready" };
      if (Number.isFinite(m.loss) && m.step !== s.steps.at(-1)) {
        patch.steps = [...s.steps, m.step];
        patch.loss = [...s.loss, m.loss];
      }
      if (m.valLoss !== null && m.step !== s.valSteps.at(-1) && (m.step === 0 || m.valLoss !== s.valLoss.at(-1))) {
        patch.valSteps = [...s.valSteps, m.step];
        patch.valLoss = [...s.valLoss, m.valLoss];
      }
      useTL.setState(patch);
      if (performance.now() - lastProbeAt > 900 || !m.running) client.probe();
      break;
    }
    case "probe":
      if (m.id === probeId || !s.probe) useTL.setState({ probe: m });
      break;
    case "sample":
      useTL.setState({ samples: [{ step: m.step, text: m.text }, ...s.samples].slice(0, 5) });
      break;
    case "generated":
      useTL.setState({ continuation: m.text, generating: false });
      break;
    case "error":
      useTL.setState({ status: "error", error: m.message, generating: false });
      break;
  }
}
