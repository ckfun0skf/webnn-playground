import { Registry, type Descriptor } from "../registry";
import type { Rng } from "../tensor";
import { Activation, Dropout, LayerNorm, Linear, Sequential } from "./layers";
import type { Module } from "./module";

/**
 * Declarative model specs. A spec is plain JSON (serializable, diffable, editable as code);
 * the layer registry turns each entry into a Module. Add a layer type by registering it.
 */
export interface LayerSpec {
  type: string;
  [key: string]: unknown;
}

export interface ModelSpec {
  inputSize: number;
  layers: LayerSpec[];
}

export interface LayerDescriptor extends Descriptor {
  /** Build the module and report the produced feature size. */
  build(spec: LayerSpec, inFeatures: number, ctx: { rng: Rng; init: string }): { module: Module; outFeatures: number };
}

export const layerTypes = new Registry<LayerDescriptor>("layer");

layerTypes.register({
  id: "dense",
  label: "Dense",
  build: (spec, inFeatures, ctx) => {
    const units = Number(spec.units);
    return {
      module: new Linear(inFeatures, units, { init: (spec.init as string) ?? ctx.init, rng: ctx.rng, bias: spec.bias !== false }),
      outFeatures: units,
    };
  },
});

layerTypes.register({
  id: "activation",
  label: "Activation",
  build: (spec, inFeatures) => ({ module: new Activation(String(spec.fn)), outFeatures: inFeatures }),
});

layerTypes.register({
  id: "dropout",
  label: "Dropout",
  build: (spec, inFeatures, ctx) => ({ module: new Dropout(Number(spec.p), ctx.rng), outFeatures: inFeatures }),
});

layerTypes.register({
  id: "layernorm",
  label: "LayerNorm",
  build: (_spec, inFeatures) => ({ module: new LayerNorm(inFeatures), outFeatures: inFeatures }),
});

export function buildModel(spec: ModelSpec, ctx: { rng: Rng; init: string }): Sequential {
  let features = spec.inputSize;
  const modules: Module[] = [];
  for (const layer of spec.layers) {
    const built = layerTypes.get(layer.type).build(layer, features, ctx);
    modules.push(built.module);
    features = built.outFeatures;
  }
  return new Sequential(modules);
}
