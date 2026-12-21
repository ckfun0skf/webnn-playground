import type { MLPNetwork } from "../../core/model";

export interface PlaygroundParameterDefinition {
  key: string;
  label: string;
  type: "number" | "boolean" | "string" | "randomSeed";
  default: number | boolean | string;
  min?: number;
  max?: number;
  step?: number;
  description?: string;
}

export interface PlaygroundDefinition {
  id: string;
  name: string;
  version: number;
  inputSize: number;
  outputSize: number;
  /** Optional names for what each input means and what each output does (shown when watching). */
  inputLabels?: string[];
  outputLabels?: string[];
  /** The world shows only a screen: its inputs are the pixels, row by row (0…1 each). */
  screen?: { width: number; height: number };
  parameters: PlaygroundParameterDefinition[];
}

export interface PlaygroundSessionMetadata {
  sessionId: string;
  generation: number;
  candidateIndex: number;
  seed: number;
}

export interface PlaygroundSessionResult {
  fitness: number;
  metrics?: Record<string, unknown>;
}

export interface PlaygroundEnvironmentContext {
  network: {
    predict(input: readonly number[]): Promise<number[]>;
  };
  finish(result: PlaygroundSessionResult): Promise<void>;
  report(metrics: Record<string, unknown>): void;
  render(view: unknown): void;
  random(): number;
  /** Advances one simulation step, applies the configured playback delay, and returns false at the optional safety step budget. */
  step(): Promise<boolean>;
  yield(): Promise<void>;
  signal: AbortSignal;
  session: Readonly<PlaygroundSessionMetadata>;
  config: Readonly<Record<string, unknown>>;
}

export interface PlaygroundEnvironmentModule {
  playgroundDefinition?: PlaygroundDefinition;
  sessionStart(context: PlaygroundEnvironmentContext): void | Promise<void>;
  sessionEnd?(
    context: PlaygroundEnvironmentContext,
    result: PlaygroundSessionResult,
  ): void | Promise<void>;
}

export type InferenceBackend = "auto" | "npu" | "low-power" | "high-performance" | "webnn-cpu" | "javascript";
export interface InferenceBackendStatus { backend: "webnn" | "javascript"; detail: string }

export interface RunPlaygroundSessionOptions {
  inferenceBackend?: InferenceBackend;
  onBackend?: (status: InferenceBackendStatus) => void;
  source: string;
  network: MLPNetwork;
  session: PlaygroundSessionMetadata;
  config?: Record<string, unknown>;
  timeoutMs?: number;
  signal?: AbortSignal;
  onReport?: (metrics: Record<string, unknown>) => void;
  onRender?: (view: unknown) => void;
  /** Called with each network input and output; only sent when given. */
  onTrace?: (input: number[], output: number[]) => void;
}
