import type { Workflow } from "./graph";
import type { BuildReport, EvolutionSettings, Generation, LiveTick, Method, NodeViews, Sources, Weights } from "./runtime";
import type { ComponentShape } from "./graph";

/** Messages between the Lab and its workflow worker, where components are built, trained and run. */

export interface GradientSettings {
  batch: number;
  lr: number;
}

export type ToWorker =
  | { type: "build"; flow: Workflow; sources: Sources; seed: number; build: number; weights?: Weights }
  | { type: "inspect"; id: number; code: string }
  | { type: "train"; method: Method; gradient: GradientSettings; evolution: EvolutionSettings }
  | { type: "pause" }
  | { type: "answer"; id: number; question: string }
  | { type: "write"; id: number; prompt: string; length: number; temperature: number }
  | { type: "play"; id: number }
  /** Live: one frame of the shared screen; with `evolve`, the population plays it game by game. */
  | { type: "tick"; pixels: Float32Array; time: number; evolve: EvolutionSettings | null }
  | { type: "weights"; id: number };

export type FromWorker =
  | { type: "built"; build: number; report: BuildReport }
  | { type: "inspected"; id: number; shape?: ComponentShape; error?: string }
  | { type: "progress"; steps: number; loss: number }
  | { type: "generation"; generation: Generation }
  | { type: "stopped"; error?: string }
  | { type: "reply"; id: number; text?: string; frames?: unknown[]; fitness?: number; weights?: Weights; error?: string }
  | { type: "ticked"; tick?: LiveTick; error?: string }
  /** Each component's pictures, by node id: after building, and every so often while it runs. */
  | { type: "views"; build: number; views: Record<string, NodeViews> };
