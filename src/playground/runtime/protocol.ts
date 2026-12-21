import type { MLPNetwork } from "../../core/model";
import type { PlaygroundSessionMetadata, PlaygroundSessionResult } from "../api/types";

export type WorkerRequest =
  | {
      type: "start";
      source: string;
      network: MLPNetwork;
      session: PlaygroundSessionMetadata;
      config: Record<string, unknown>;
      renderEnabled: boolean;
      reportEnabled: boolean;
      /** Post every network call's input and output (for watching an agent think). */
      traceEnabled?: boolean;
      inferenceBackend: "auto" | "npu" | "low-power" | "high-performance" | "webnn-cpu" | "javascript";
    }
  | { type: "finish-ack" }
  | { type: "cancel"; reason: string };

export type WorkerMessage =
  | { type: "backend"; backend: "webnn" | "javascript"; detail: string }
  | { type: "report"; metrics: Record<string, unknown> }
  | { type: "render"; view: unknown }
  | { type: "trace"; input: number[]; output: number[] }
  | { type: "finish"; result: PlaygroundSessionResult }
  | { type: "cleanup-complete" }
  | { type: "incomplete" }
  | { type: "cancelled" }
  | { type: "error"; message: string; stack?: string };
