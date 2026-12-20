import { MODEL_SCHEMA_VERSION, type ActivationFunction, type DenseLayer, type MLPNetwork } from "../core/model";
import { Linear, type Module } from "../core/nn";
import type { Encoding } from "../data/table";
import type { Port } from "./types";

/*
 * Conversions between the training engine's modules and the portable dense-network format
 * (core/model) that inference, neuroevolution and ONNX export share.
 */

const PORTABLE: ActivationFunction[] = ["linear", "relu", "tanh", "sigmoid", "softmax"];

export const isPortableActivation = (a: string): a is ActivationFunction => PORTABLE.includes(a as ActivationFunction);

function linears(model: Module): Linear[] {
  return model.modules().filter((m): m is Linear => m instanceof Linear);
}

/** Copies a dense Sequential (Linear, activation, …, Linear) into the portable format. */
export function moduleToMlp(model: Module, hidden: { activation: string }[], name: string, last: ActivationFunction = "linear"): MLPNetwork {
  const ls = linears(model);
  const id = `network-${Date.now().toString(36)}`;
  const layers: DenseLayer[] = ls.map((l, k) => {
    const I = l.inFeatures;
    const O = l.outFeatures;
    const w = l.weight.data;
    const b = l.bias?.data;
    const act = k < hidden.length ? hidden[k].activation : last;
    return {
      id: `${id}-layer-${k + 1}`,
      type: "dense",
      units: O,
      activation: isPortableActivation(act) ? act : "relu",
      useBias: true,
      weights: Array.from({ length: O }, (_, o) => Array.from({ length: I }, (_, i) => w[i * O + o])),
      biases: Array.from({ length: O }, (_, o) => (b ? b[o] : 0)),
    };
  });
  return { schemaVersion: MODEL_SCHEMA_VERSION, id, name, kind: "mlp", inputSize: ls[0]?.inFeatures ?? 1, layers };
}

/** Loads portable weights into a dense Sequential of the same shape. */
export function loadMlpIntoModule(model: Module, network: MLPNetwork): void {
  const ls = linears(model);
  if (ls.length !== network.layers.length) throw new Error("The saved network has a different number of layers.");
  ls.forEach((l, k) => {
    const layer = network.layers[k];
    const O = l.outFeatures;
    const I = l.inFeatures;
    if (layer.units !== O || layer.weights[0]?.length !== I) throw new Error("The saved network has a different shape.");
    for (let o = 0; o < O; o += 1) for (let i = 0; i < I; i += 1) l.weight.data[i * O + o] = layer.weights[o][i];
    if (l.bias) for (let o = 0; o < O; o += 1) l.bias.data[o] = layer.biases[o];
  });
}

/** True when every input is a number, so standardization can be folded into the weights. */
export function canFold(enc: Encoding): boolean {
  return enc.features.every((f) => f.kind === "number");
}

/**
 * A network trained on standardized table columns, rewritten to take and give plain numbers:
 * input scaling moves into the first layer, output scaling into the last. Category outputs end
 * in softmax so outputs read as probabilities.
 */
export function foldEncoding(network: MLPNetwork, enc: Encoding): MLPNetwork {
  if (!canFold(enc)) throw new Error("Category inputs need the table's encoder.");
  const layers = network.layers.map((l) => ({ ...l, weights: l.weights.map((r) => [...r]), biases: [...l.biases] }));
  const first = layers[0];
  enc.features.forEach((f, i) => {
    if (f.kind !== "number") return;
    for (let o = 0; o < first.units; o += 1) {
      const w = first.weights[o][i] / f.std;
      first.weights[o][i] = w;
      first.biases[o] -= w * f.mean;
    }
  });
  const last = layers[layers.length - 1];
  if (enc.target.kind === "number") {
    enc.target.columns.forEach((t, o) => {
      last.weights[o] = last.weights[o].map((w) => w * t.std);
      last.biases[o] = last.biases[o] * t.std + t.mean;
    });
  } else {
    last.activation = "softmax";
  }
  return { ...network, id: `${network.id}-raw`, layers };
}

export function portsOf(enc: Encoding): { inputs: Port[]; outputs: Port[] } {
  return {
    inputs: enc.features.map((f) => (f.kind === "number" ? { name: f.name, kind: "number" } : { name: f.name, kind: "category", categories: f.categories })),
    outputs: enc.target.kind === "category" ? [{ name: enc.target.name, kind: "category", categories: enc.target.categories }] : enc.target.columns.map((c) => ({ name: c.name, kind: "number" })),
  };
}

export const shapeOf = (n: MLPNetwork) => [n.inputSize, ...n.layers.map((l) => l.units)].join("→");
