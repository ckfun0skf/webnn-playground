import { create } from "zustand";
import { optimizers } from "../../core/optim";
import { defaultsOf } from "../../core/registry";
import { datasets2d } from "../../data/datasets2d";
import type { LabConfig } from "./engine";

export const DEFAULT_CONFIG: LabConfig = {
  dataset: "spiral",
  points: 400,
  noise: 0.35,
  trainRatio: 0.7,
  seed: 1,
  features: ["x", "y"],
  hidden: [
    { units: 8, activation: "tanh" },
    { units: 8, activation: "tanh" },
    { units: 6, activation: "tanh" },
  ],
  init: "xavier",
  optimizer: "adam",
  hyper: { ...defaultsOf(optimizers.get("adam").hyper), lr: 0.03 },
  loss: "cross-entropy",
  batchSize: 16,
  l1: 0,
  l2: 0,
  dropout: 0,
};

export interface RunRecord {
  id: number;
  label: string;
  color: string;
  visible: boolean;
  config: LabConfig;
  steps: number[];
  trainLoss: number[];
  testLoss: number[];
  finalTrain: number;
  finalTest: number;
  finalAcc: number;
}

export const RUN_COLORS = ["#a78bfa", "#f472b6", "#34d399", "#fbbf24", "#fb7185", "#22d3ee", "#c084fc", "#facc15"];

const STORAGE_KEY = "webnn-playground:neural-lab:config";

function sanitize(raw: unknown): LabConfig {
  const c = { ...DEFAULT_CONFIG, ...(raw as Partial<LabConfig>) };
  if (!datasets2d.has(c.dataset)) c.dataset = DEFAULT_CONFIG.dataset;
  if (!optimizers.has(c.optimizer)) {
    c.optimizer = DEFAULT_CONFIG.optimizer;
    c.hyper = DEFAULT_CONFIG.hyper;
  }
  if (!Array.isArray(c.hidden)) c.hidden = DEFAULT_CONFIG.hidden;
  return c;
}

export function encodeConfig(c: LabConfig): string {
  return btoa(unescape(encodeURIComponent(JSON.stringify(c)))).replace(/=+$/, "");
}

export function decodeConfig(s: string): LabConfig | null {
  try {
    return sanitize(JSON.parse(decodeURIComponent(escape(atob(s)))));
  } catch {
    return null;
  }
}

function initialConfig(): LabConfig {
  const fromUrl = new URLSearchParams(window.location.hash.split("?")[1] ?? "").get("c");
  if (fromUrl) {
    const c = decodeConfig(fromUrl);
    if (c) return c;
  }
  try {
    const saved = localStorage.getItem(STORAGE_KEY);
    if (saved) return sanitize(JSON.parse(saved));
  } catch {
    /* ignore corrupt storage */
  }
  return DEFAULT_CONFIG;
}

interface LabState {
  config: LabConfig;
  running: boolean;
  speed: number;
  showTest: boolean;
  discretize: boolean;
  paintClass: number;
  painting: boolean;
  runs: RunRecord[];
  /** Bumped when the network must be rebuilt (structural change or reset). */
  generation: number;
  set(patch: Partial<LabConfig>, structural: boolean): void;
  setUi(patch: Partial<Pick<LabState, "running" | "speed" | "showTest" | "discretize" | "paintClass" | "painting">>): void;
  reset(): void;
  addRun(run: Omit<RunRecord, "id" | "color" | "visible">): void;
  toggleRun(id: number): void;
  removeRun(id: number): void;
}

let runId = 1;

export const useLab = create<LabState>((set) => ({
  config: initialConfig(),
  running: false,
  speed: 0,
  showTest: false,
  discretize: false,
  paintClass: 0,
  painting: false,
  runs: [],
  generation: 0,
  set: (patch, structural) =>
    set((s) => {
      const config = { ...s.config, ...patch };
      localStorage.setItem(STORAGE_KEY, JSON.stringify(config));
      return structural ? { config, generation: s.generation + 1 } : { config };
    }),
  setUi: (patch) => set(patch),
  reset: () => set((s) => ({ generation: s.generation + 1 })),
  addRun: (run) =>
    set((s) => {
      const used = new Set(s.runs.map((r) => r.color));
      const color = RUN_COLORS.find((c) => !used.has(c)) ?? RUN_COLORS[runId % RUN_COLORS.length];
      const runs = [...s.runs, { ...run, id: runId++, color, visible: true }];
      return { runs: runs.slice(-8) };
    }),
  toggleRun: (id) => set((s) => ({ runs: s.runs.map((r) => (r.id === id ? { ...r, visible: !r.visible } : r)) })),
  removeRun: (id) => set((s) => ({ runs: s.runs.filter((r) => r.id !== id) })),
}));

/** Human summary of a config, used to label archived runs. */
export function describeConfig(c: LabConfig): string {
  const arch = c.hidden.map((h) => h.units).join("-") || "linear";
  const acts = [...new Set(c.hidden.map((h) => h.activation))].join("/");
  const lr = Number(c.hyper.lr);
  const reg = [c.l2 ? `L2 ${c.l2}` : "", c.l1 ? `L1 ${c.l1}` : "", c.dropout ? `drop ${c.dropout}` : ""].filter(Boolean).join(" ");
  return `${optimizers.get(c.optimizer).label} η=${lr} · ${arch} ${acts} · bs ${c.batchSize}${reg ? ` · ${reg}` : ""}`;
}

/** Training speeds: steps per animation frame, 0 = as many as fit in a frame. */
export const SPEEDS = [
  { value: 1, label: "1×" },
  { value: 5, label: "5×" },
  { value: 25, label: "25×" },
  { value: 0, label: "Max" },
];

/** Architecture limits for the visual builder. */
export const MAX_UNITS = 8;
export const MAX_LAYERS = 6;
