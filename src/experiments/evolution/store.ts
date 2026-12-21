import { create } from "zustand";
import type { ActivationFunction, MLPNetwork } from "../../core/model";
import { PLAYGROUND_TEMPLATES } from "../../playground/templates";
import type { InferenceBackend } from "../../playground/api";
import { DEFAULT_NEUROEVOLUTION_CONFIG, type NeuroevolutionConfig } from "../../training/neuroevolution";

export const HIDDEN_PRESETS: Record<string, number[]> = { none: [], "8": [8], "16": [16], "16-8": [16, 8], "24-12": [24, 12] };
export const HIDDEN_ORDER = ["none", "8", "16", "16-8", "24-12"];
export const WEBNN = typeof navigator !== "undefined" && "ml" in navigator;
const SOURCE_KEY = "webnn-playground:evolution:source";

interface EvoState {
  template: string;
  source: string;
  hidden: string;
  activation: ActivationFunction;
  config: NeuroevolutionConfig;
  envParams: Record<string, number>;
  backend: InferenceBackend;
  view: "population" | "code";
  /** A saved network to start evolving from, instead of random weights. */
  seed: { id: string; name: string; network: MLPNetwork } | null;
  set(patch: Partial<Omit<EvoState, "set">>): void;
}

const savedSource = (() => {
  try {
    return JSON.parse(localStorage.getItem(SOURCE_KEY) ?? "null") as { template: string; source?: string } | null;
  } catch {
    return null;
  }
})();
const initialTemplate = PLAYGROUND_TEMPLATES.find((t) => t.id === (savedSource?.template ?? "snake")) ?? PLAYGROUND_TEMPLATES[1];

export const useEvo = create<EvoState>((set) => ({
  template: initialTemplate.id,
  source: savedSource?.source ?? initialTemplate.source,
  hidden: "16",
  activation: "tanh",
  config: {
    ...DEFAULT_NEUROEVOLUTION_CONFIG,
    populationSize: 48,
    generations: 60,
    eliteCount: 4,
    mutationRate: 0.15,
    mutationScale: 0.4,
    maxConcurrentEvaluations: Math.max(1, Math.min(8, Math.floor((navigator.hardwareConcurrency || 4) / 2))),
  },
  envParams: Object.fromEntries(initialTemplate.parameters.map((p) => [p.key, Number(p.default)])),
  backend: "javascript",
  view: "population",
  seed: null,
  set: (patch) =>
    set((s) => {
      const next = { ...s, ...patch };
      if (patch.source !== undefined || patch.template !== undefined) {
        // Persist only edited code, so unedited templates pick up upstream improvements.
        const pristine = PLAYGROUND_TEMPLATES.find((t) => t.id === next.template)?.source === next.source;
        if (pristine) localStorage.setItem(SOURCE_KEY, JSON.stringify({ template: next.template }));
        else localStorage.setItem(SOURCE_KEY, JSON.stringify({ template: next.template, source: next.source }));
      }
      return patch;
    }),
}));

/** Read a string array such as `inputLabels: ["a", "b"]` from environment source. */
function stringsOf(source: string, key: string, count: number): string[] | undefined {
  // Commented-out examples are not names.
  const code = source.replace(/^\s*\/\/.*$/gm, "");
  const body = new RegExp(`${key}\\s*:\\s*\\[([^\\]]*)\\]`).exec(code)?.[1];
  if (body === undefined) return undefined;
  const items = [...body.matchAll(/"((?:[^"\\]|\\.)*)"|'((?:[^'\\]|\\.)*)'/g)].map((m) => m[1] ?? m[2]);
  return items.length === count ? items : undefined;
}

/** Names the environment gives its inputs and outputs, when it gives one for each. */
export function labelsOf(source: string, dims: { inputSize: number; outputSize: number }): { inputs?: string[]; outputs?: string[] } {
  return { inputs: stringsOf(source, "inputLabels", dims.inputSize), outputs: stringsOf(source, "outputLabels", dims.outputSize) };
}

/** Read input/output sizes from the source's `playgroundDefinition`, falling back to the template. */
export function dimensionsOf(source: string, templateId: string): { inputSize: number; outputSize: number } {
  const t = PLAYGROUND_TEMPLATES.find((x) => x.id === templateId)!;
  const inputSize = Number(/inputSize\s*:\s*(\d+)/.exec(source)?.[1] ?? t.inputSize);
  const outputSize = Number(/outputSize\s*:\s*(\d+)/.exec(source)?.[1] ?? t.outputSize);
  return { inputSize, outputSize };
}
