import { Registry, type Descriptor } from "../registry";
import { unary, type Tensor } from "../tensor";

export interface ActivationDescriptor extends Descriptor {
  formula: string;
  /** Scalar function — also used to draw the curve preview. */
  f: (x: number) => number;
  /** Derivative expressed with the input `x` and output `y` (whichever is cheaper). */
  df: (x: number, y: number) => number;
}

export const activations = new Registry<ActivationDescriptor>("activation");

const SQRT_2_OVER_PI = Math.sqrt(2 / Math.PI);
const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));

activations.register({ id: "linear", label: "Linear", formula: "x", f: (x) => x, df: () => 1 });
activations.register({ id: "relu", label: "ReLU", formula: "max(0, x)", f: (x) => (x > 0 ? x : 0), df: (x) => (x > 0 ? 1 : 0) });
activations.register({
  id: "leaky-relu",
  label: "Leaky ReLU",
  formula: "max(0.01x, x)",
  f: (x) => (x > 0 ? x : 0.01 * x),
  df: (x) => (x > 0 ? 1 : 0.01),
});
activations.register({
  id: "elu",
  label: "ELU",
  formula: "x > 0 ? x : eˣ − 1",
  f: (x) => (x > 0 ? x : Math.exp(x) - 1),
  df: (x, y) => (x > 0 ? 1 : y + 1),
});
activations.register({ id: "tanh", label: "Tanh", formula: "tanh(x)", f: Math.tanh, df: (_x, y) => 1 - y * y });
activations.register({ id: "sigmoid", label: "Sigmoid", formula: "1 / (1 + e⁻ˣ)", f: sigmoid, df: (_x, y) => y * (1 - y) });
activations.register({
  id: "gelu",
  label: "GELU",
  formula: "x·Φ(x)",
  f: (x) => 0.5 * x * (1 + Math.tanh(SQRT_2_OVER_PI * (x + 0.044715 * x ** 3))),
  df: (x) => {
    const u = SQRT_2_OVER_PI * (x + 0.044715 * x ** 3);
    const t = Math.tanh(u);
    return 0.5 * (1 + t) + 0.5 * x * (1 - t * t) * SQRT_2_OVER_PI * (1 + 3 * 0.044715 * x * x);
  },
});
activations.register({
  id: "silu",
  label: "SiLU / Swish",
  formula: "x·σ(x)",
  f: (x) => x * sigmoid(x),
  df: (x) => {
    const s = sigmoid(x);
    return s * (1 + x * (1 - s));
  },
});
activations.register({
  id: "softplus",
  label: "Softplus",
  formula: "ln(1 + eˣ)",
  f: (x) => (x > 20 ? x : Math.log1p(Math.exp(x))),
  df: (x) => sigmoid(x),
});
activations.register({ id: "sin", label: "Sine", formula: "sin(x)", f: Math.sin, df: (x) => Math.cos(x) });

export function applyActivation(id: string, x: Tensor): Tensor {
  if (id === "linear") return x;
  const a = activations.get(id);
  return unary(x, a.f, a.df);
}
