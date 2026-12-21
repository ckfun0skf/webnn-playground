import type { MLPNetwork } from "../core/model";
import type { DataTable, Encoding } from "../data/table";
import type { TLConfig } from "../training/gpt/protocol";
import type { Workflow } from "../workflow/graph";

/*
 * The library is the hub everything connects through. Tools save what they make as assets;
 * any tool that can use an asset registers an action for it (see actions.ts). A network trained
 * by supervised learning can seed evolution, code can generate a table, a table can become text
 * for a language model, and so on, without the tools knowing about each other.
 */

export type AssetKind = "network" | "dataset" | "text" | "code";

/** How a network came to be. */
export type Origin = "design" | "supervised" | "evolution" | "language" | "import" | "workflow";

export interface Port {
  name: string;
  kind: "number" | "category";
  categories?: string[];
}

/** A dense network. `encoding` is set when it was trained on a table and expects encoded inputs. */
export interface MlpBody {
  format: "mlp";
  network: MLPNetwork;
  inputs: Port[];
  outputs: Port[];
  encoding?: Encoding;
  /** The table it learned from, so it can be reopened and checked. */
  table?: DataTable;
  hidden?: { units: number; activation: string }[];
  /** How it was trained, so its held-back examples stay held back when reopened. */
  trainedWith?: { seed: number; holdout: number; epochs: number };
  /** Neuroevolution: the environment module it was evolved in. */
  environment?: { template: string; name: string; source: string };
}

export interface GptBody {
  format: "gpt";
  config: TLConfig;
  /** The training text; the tokenizer is rebuilt from it deterministically. */
  text: string;
  textName: string;
  weights: Record<string, { shape: number[]; data: number[] }>;
  vocab: string[];
  steps: number;
}

/** A Lab workflow: its components and wiring, and the weights each one learned. */
export interface WorkflowBody {
  format: "workflow";
  flow: Workflow;
  weights: Record<string, { shape: number[]; data: number[] }[]>;
}

export type NetworkBody = MlpBody | GptBody | WorkflowBody;

export interface CodeBody {
  /** What the module exports: `sessionStart` (an environment with a fitness) or `generate` (examples). */
  role: "environment" | "generator";
  source: string;
  /** Environments: the template it started from, for its settings. */
  template?: string;
}

export type AssetBody =
  | { kind: "network"; body: NetworkBody }
  | { kind: "dataset"; body: { table: DataTable } }
  | { kind: "text"; body: { text: string } }
  | { kind: "code"; body: CodeBody };

export interface AssetMeta {
  id: string;
  kind: AssetKind;
  name: string;
  /** One line: shape, size, score. */
  summary: string;
  origin: Origin;
  trained?: boolean;
  /** Headline numbers worth showing, e.g. accuracy or fitness. */
  metrics?: Record<string, number>;
  /** Networks: which kind, and how many numbers go in and come out. */
  format?: NetworkBody["format"];
  inputs?: number;
  outputs?: number;
  /** Networks trained on a table expect encoded inputs; raw ones take plain numbers. */
  encoded?: boolean;
  /** Code: environment or generator. */
  role?: CodeBody["role"];
  createdAt: number;
  updatedAt: number;
  bytes: number;
}

export type Asset = AssetMeta & AssetBody;

export type NewAsset = Omit<AssetMeta, "id" | "createdAt" | "updatedAt" | "bytes"> & AssetBody;

export const KIND_LABEL: Record<AssetKind, string> = {
  network: "Networks",
  dataset: "Example tables",
  text: "Texts",
  code: "Code",
};

export const ORIGIN_LABEL: Record<Origin, string> = {
  design: "Untrained design",
  supervised: "Trained on examples",
  evolution: "Evolved",
  language: "Language model",
  import: "Imported",
  workflow: "Lab workflow",
};
