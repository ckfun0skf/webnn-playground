import type { Workflow } from "./graph";
import type { BuildReport, EvolutionSettings, Generation, Method, Sources } from "./runtime";
import type { ComponentShape } from "./graph";

/** Messages between the Lab and its workflow worker, where components are built, trained and run. */

export interface GradientSettings {
  batch: number;
  lr: number;
}

export type ToWorker =
  | { type: "build"; flow: Workflow; sources: Sources; seed: number; build: number }
  | { type: "inspect"; id: number; code: string }
  | { type: "train"; method: Method; gradient: GradientSettings; evolution: EvolutionSettings }
  | { type: "pause" }
  | { type: "answer"; id: number; question: string }
  | { type: "write"; id: number; prompt: string; length: number; temperature: number }
  | { type: "play"; id: number };

export type FromWorker =
  | { type: "built"; build: number; report: BuildReport }
  | { type: "inspected"; id: number; shape?: ComponentShape; error?: string }
  | { type: "progress"; steps: number; loss: number }
  | { type: "generation"; generation: Generation }
  | { type: "stopped"; error?: string }
  | { type: "reply"; id: number; text?: string; frames?: unknown[]; fitness?: number; error?: string };
