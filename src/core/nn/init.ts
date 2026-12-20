import { Registry, type Descriptor } from "../registry";
import type { Rng } from "../tensor";

export interface InitializerDescriptor extends Descriptor {
  hint: string;
  /** Fill `out` for a weight matrix with the given fan-in / fan-out. */
  fill(out: Float32Array, fanIn: number, fanOut: number, rng: Rng): void;
}

export const initializers = new Registry<InitializerDescriptor>("initializer");

const normal = (out: Float32Array, std: number, rng: Rng) => {
  for (let i = 0; i < out.length; i += 1) out[i] = rng.normal() * std;
};
const uniform = (out: Float32Array, limit: number, rng: Rng) => {
  for (let i = 0; i < out.length; i += 1) out[i] = (rng() * 2 - 1) * limit;
};

initializers.register({
  id: "xavier",
  label: "Xavier / Glorot",
  hint: "U(±√(6/(fan_in+fan_out))) — balanced for tanh/sigmoid",
  fill: (out, fi, fo, rng) => uniform(out, Math.sqrt(6 / (fi + fo)), rng),
});
initializers.register({
  id: "he",
  label: "He / Kaiming",
  hint: "N(0, √(2/fan_in)) — designed for ReLU",
  fill: (out, fi, _fo, rng) => normal(out, Math.sqrt(2 / fi), rng),
});
initializers.register({
  id: "lecun",
  label: "LeCun",
  hint: "N(0, √(1/fan_in)) — for SELU / linear",
  fill: (out, fi, _fo, rng) => normal(out, Math.sqrt(1 / fi), rng),
});
initializers.register({
  id: "small",
  label: "Small normal",
  hint: "N(0, 0.01) — signals vanish in deep nets",
  fill: (out, _fi, _fo, rng) => normal(out, 0.01, rng),
});
initializers.register({
  id: "large",
  label: "Large normal",
  hint: "N(0, 1) — activations saturate / explode",
  fill: (out, _fi, _fo, rng) => normal(out, 1, rng),
});
initializers.register({
  id: "zeros",
  label: "Zeros",
  hint: "All neurons stay identical — symmetry is never broken",
  fill: (out) => out.fill(0),
});
