import type { Workflow } from "./graph";

/**
 * Starting workflows. Each one is a few components wired together; open one, then change any
 * part of it — swap the examples, widen the network, add a component of your own.
 */
export interface WorkflowTemplate {
  id: string;
  label: string;
  summary: string;
  flow: Workflow;
  /** Training settings that suit it (a transformer trains on smaller batches). */
  batch?: number;
  lr?: number;
}

const wire = (id: string, from: string, fromPort: string, to: string, toPort: string) => ({ id, from: { node: from, port: fromPort }, to: { node: to, port: toPort } });

export const TEMPLATES: WorkflowTemplate[] = [
  {
    id: "numbers",
    label: "Learn from examples",
    summary: "A table of examples → a neural network → learn the answers.",
    batch: 32,
    lr: 0.005,
    flow: {
      nodes: [
        { id: "data", type: "examples", props: {}, x: 24, y: 120 },
        { id: "net", type: "network", props: {}, x: 262, y: 60 },
        { id: "goal", type: "answer", props: {}, x: 500, y: 150 },
      ],
      wires: [wire("w1", "data", "questions", "net", "in"), wire("w2", "net", "out", "goal", "guess"), wire("w3", "data", "answers", "goal", "answers")],
      custom: [],
    },
  },
  {
    id: "gpt",
    label: "A tiny GPT",
    summary: "Text → tokenizer → embedding → transformer → predict the next token.",
    batch: 8,
    lr: 0.003,
    flow: {
      nodes: [
        { id: "text", type: "text", props: {}, x: 24, y: 40 },
        { id: "tok", type: "tokenizer", props: { method: "char", context: 32 }, x: 24, y: 170 },
        { id: "emb", type: "embedding", props: { size: 48 }, x: 262, y: 40 },
        { id: "tf", type: "transformer", props: { blocks: 2, heads: "4" }, x: 262, y: 190 },
        { id: "goal", type: "next-token", props: {}, x: 500, y: 110 },
      ],
      wires: [
        wire("w1", "text", "text", "tok", "text"),
        wire("w2", "tok", "tokens", "emb", "tokens"),
        wire("w3", "emb", "out", "tf", "in"),
        wire("w4", "tf", "out", "goal", "guess"),
        wire("w5", "tok", "next", "goal", "next"),
      ],
      custom: [],
    },
  },
  {
    id: "snake",
    label: "Evolve a Snake player",
    summary: "A game world plays the network; the best scorers breed the next generation.",
    flow: {
      nodes: [
        { id: "world", type: "world", props: { world: "template:snake" }, x: 40, y: 110 },
        { id: "net", type: "network", props: { layers: "12" }, x: 340, y: 110 },
      ],
      wires: [wire("w1", "world", "sees", "net", "in"), wire("w2", "net", "out", "world", "moves")],
      custom: [],
    },
  },
  {
    id: "pixels",
    label: "Play from the screen",
    summary: "The network sees only pixels: a screen encoder turns them into numbers.",
    flow: {
      nodes: [
        { id: "world", type: "world", props: { world: "template:pixel-catch" }, x: 24, y: 130 },
        { id: "enc", type: "screen-encoder", props: { block: 1 }, x: 262, y: 40 },
        { id: "net", type: "network", props: { layers: "16" }, x: 500, y: 130 },
      ],
      wires: [wire("w1", "world", "screen", "enc", "screen"), wire("w2", "enc", "out", "net", "in"), wire("w3", "net", "out", "world", "moves")],
      custom: [],
    },
  },
  {
    id: "live",
    label: "Play a shared screen",
    summary: "Share a game's window: the network sees only its pixels, presses keys, and a referee scores each game.",
    flow: {
      nodes: [
        { id: "screen", type: "shared-screen", props: {}, x: 24, y: 60 },
        { id: "enc", type: "screen-encoder", props: { block: 2 }, x: 262, y: 20 },
        { id: "net", type: "network", props: { layers: "16" }, x: 500, y: 20 },
        { id: "keys", type: "keys", props: {}, x: 738, y: 40 },
        { id: "ref", type: "referee", props: {}, x: 262, y: 200 },
      ],
      wires: [
        wire("w1", "screen", "screen", "enc", "screen"),
        wire("w2", "enc", "out", "net", "in"),
        wire("w3", "net", "out", "keys", "moves"),
        wire("w4", "screen", "screen", "ref", "screen"),
      ],
      custom: [],
    },
  },
];
