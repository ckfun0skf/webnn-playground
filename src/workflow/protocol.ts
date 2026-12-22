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
  /**
   * Trains a copy of the workflow, which starts from the workflow's weights; the workflow itself
   * changes only on `apply`. Sent again while training, it updates the settings. `stopAfter`:
   * steps or generations to stop at (0: until paused). `watch`: send pictures and games to see.
   * `pace`: 0 for full speed; else steps a second (gradient descent), or frames a second of
   * every generation's best game, played out before the next one (neuroevolution, watched).
   */
  | { type: "train"; method: Method; gradient: GradientSettings; evolution: EvolutionSettings; stopAfter: number; watch: boolean; pace: number }
  | { type: "pause" }
  /** Drops the copy in training; the next one starts from new random weights. */
  | { type: "reset"; seed: number }
  /** Puts the trained weights (the champion's, after neuroevolution) into the workflow. */
  | { type: "apply"; id: number }
  /** Runs the workflow in its world, game after game, `speed` frames a second. */
  | { type: "run"; world: Record<string, number>; speed: number }
  | { type: "speed"; speed: number }
  | { type: "stop" }
  | { type: "answer"; id: number; question: string }
  | { type: "write"; id: number; prompt: string; length: number; temperature: number }
  /** Live: one frame of the shared screen, for the workflow; with `evolve`, for the population in training. */
  | { type: "tick"; pixels: Float32Array; time: number; evolve: EvolutionSettings | null }
  | { type: "weights"; id: number };

export type FromWorker =
  /** `kept`: how many components got the weights that came with the build. */
  | { type: "built"; build: number; report: BuildReport; kept: number }
  | { type: "inspected"; id: number; shape?: ComponentShape; error?: string }
  | { type: "progress"; steps: number; loss: number }
  | { type: "generation"; generation: Generation }
  /** A game of the training population's best player, to watch. `champion`: the best ever. */
  | { type: "replay"; generation: number; score: number; champion: boolean; frames: unknown[]; fps?: number }
  /** The running workflow's game: one frame, then its score when it ends. */
  | { type: "frame"; build: number; frame: unknown }
  | { type: "game"; build: number; score: number }
  | { type: "stopped"; error?: string }
  | { type: "reply"; id: number; text?: string; weights?: Weights; error?: string }
  | { type: "ticked"; tick?: LiveTick; error?: string }
  /** Each component's pictures, by node id: after building, and every so often while it runs. */
  | { type: "views"; build: number; of: "training" | "workflow"; views: Record<string, NodeViews> };
