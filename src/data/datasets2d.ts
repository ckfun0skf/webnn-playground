import { Registry, type Descriptor } from "../core/registry";
import { createRng, type Rng } from "../core/tensor";
import type { Task } from "../core/loss";

/** A 2-D point. Classification points carry a class index; regression points a value in [-1, 1]. */
export interface Point {
  x: number;
  y: number;
  label: number;
}

export interface Dataset2DDescriptor extends Descriptor {
  task: Task;
  classes: number;
  generate(n: number, noise: number, rng: Rng): Point[];
}

/** Domain of every 2-D dataset: x, y ∈ [-6, 6]. */
export const DOMAIN = 6;

export const datasets2d = new Registry<Dataset2DDescriptor>("dataset");

const jitter = (rng: Rng, noise: number) => rng.normal() * noise;

datasets2d.register({
  id: "circle",
  label: "Circle",
  task: "classification",
  classes: 2,
  generate: (n, noise, rng) =>
    Array.from({ length: n }, (_, i) => {
      const inner = i % 2 === 0;
      const r = inner ? rng() * 2.2 : 3.4 + rng() * 1.8;
      const a = rng() * Math.PI * 2;
      return { x: r * Math.cos(a) + jitter(rng, noise), y: r * Math.sin(a) + jitter(rng, noise), label: inner ? 1 : 0 };
    }),
});

datasets2d.register({
  id: "xor",
  label: "XOR",
  task: "classification",
  classes: 2,
  generate: (n, noise, rng) =>
    Array.from({ length: n }, () => {
      const pad = 0.3;
      let x = (rng() * 2 - 1) * 5;
      let y = (rng() * 2 - 1) * 5;
      x += x > 0 ? pad : -pad;
      y += y > 0 ? pad : -pad;
      return { x: x + jitter(rng, noise), y: y + jitter(rng, noise), label: x * y >= 0 ? 1 : 0 };
    }),
});

datasets2d.register({
  id: "gaussian",
  label: "Two blobs",
  task: "classification",
  classes: 2,
  generate: (n, noise, rng) =>
    Array.from({ length: n }, (_, i) => {
      const c = i % 2;
      const s = 0.9 + noise;
      return { x: (c ? 2.2 : -2.2) + rng.normal() * s, y: (c ? 2.2 : -2.2) + rng.normal() * s, label: c };
    }),
});

datasets2d.register({
  id: "spiral",
  label: "Spiral",
  task: "classification",
  classes: 2,
  generate: (n, noise, rng) => spiral(n, 2, noise, rng),
});

datasets2d.register({
  id: "spiral3",
  label: "3-arm spiral",
  task: "classification",
  classes: 3,
  generate: (n, noise, rng) => spiral(n, 3, noise, rng),
});

datasets2d.register({
  id: "moons",
  label: "Moons",
  task: "classification",
  classes: 2,
  generate: (n, noise, rng) =>
    Array.from({ length: n }, (_, i) => {
      const c = i % 2;
      const t = rng() * Math.PI;
      const x = c ? 1 - Math.cos(t) : Math.cos(t);
      const y = c ? 0.5 - Math.sin(t) : Math.sin(t);
      return { x: (x - 0.5) * 3.4 + jitter(rng, noise), y: (y - 0.25) * 3.4 + jitter(rng, noise), label: c };
    }),
});

datasets2d.register({
  id: "checker",
  label: "Checkerboard",
  task: "classification",
  classes: 2,
  generate: (n, noise, rng) =>
    Array.from({ length: n }, () => {
      const x = (rng() * 2 - 1) * 5.6;
      const y = (rng() * 2 - 1) * 5.6;
      const label = (Math.floor(x / 2.8 + 2) + Math.floor(y / 2.8 + 2)) % 2;
      return { x: x + jitter(rng, noise), y: y + jitter(rng, noise), label };
    }),
});

datasets2d.register({
  id: "rings",
  label: "4 classes · rings",
  task: "classification",
  classes: 4,
  generate: (n, noise, rng) =>
    Array.from({ length: n }, (_, i) => {
      const c = i % 4;
      const r = 0.6 + c * 1.35 + rng() * 0.7;
      const a = rng() * Math.PI * 2;
      return { x: r * Math.cos(a) + jitter(rng, noise), y: r * Math.sin(a) + jitter(rng, noise), label: c };
    }),
});

datasets2d.register({
  id: "blank",
  label: "Blank canvas",
  task: "classification",
  classes: 2,
  generate: () => [],
});

datasets2d.register({
  id: "plane",
  label: "Plane",
  task: "regression",
  classes: 0,
  generate: (n, noise, rng) => regression(n, noise, rng, (x, y) => (x + y) / 12),
});

datasets2d.register({
  id: "bumps",
  label: "Gaussian bumps",
  task: "regression",
  classes: 0,
  generate: (n, noise, rng) =>
    regression(n, noise, rng, (x, y) => {
      const g = (cx: number, cy: number) => Math.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 5);
      return g(2.5, 2.5) + g(-2.5, -2.5) - g(2.5, -2.5) - g(-2.5, 2.5);
    }),
});

datasets2d.register({
  id: "ripple",
  label: "Ripple",
  task: "regression",
  classes: 0,
  generate: (n, noise, rng) => regression(n, noise, rng, (x, y) => Math.sin(Math.hypot(x, y) * 1.2) * Math.exp(-Math.hypot(x, y) / 9)),
});

function spiral(n: number, arms: number, noise: number, rng: Rng): Point[] {
  return Array.from({ length: n }, (_, i) => {
    const c = i % arms;
    const t = rng();
    const r = t * 5.4 + 0.2;
    const a = t * 3.2 * Math.PI + (c * 2 * Math.PI) / arms;
    return { x: r * Math.sin(a) + jitter(rng, noise * 0.6), y: r * Math.cos(a) + jitter(rng, noise * 0.6), label: c };
  });
}

function regression(n: number, noise: number, rng: Rng, f: (x: number, y: number) => number): Point[] {
  return Array.from({ length: n }, () => {
    const x = (rng() * 2 - 1) * DOMAIN;
    const y = (rng() * 2 - 1) * DOMAIN;
    return { x, y, label: Math.max(-1, Math.min(1, f(x, y) + rng.normal() * noise * 0.2)) };
  });
}

/* ------------------------------------------------------------------ */
/* Input feature transforms                                            */
/* ------------------------------------------------------------------ */

export interface FeatureDescriptor extends Descriptor {
  /** What the input means, in plain words. */
  hint: string;
  f(x: number, y: number): number;
}

export const features = new Registry<FeatureDescriptor>("feature");
const s = 1 / DOMAIN;
features.register({ id: "x", label: "x₁", hint: "How far right the dot is.", f: (x) => x * s });
features.register({ id: "y", label: "x₂", hint: "How far up the dot is.", f: (_x, y) => y * s });
features.register({ id: "xx", label: "x₁²", hint: "x₁ squared: big at both the far left and far right.", f: (x) => (x * s) ** 2 });
features.register({ id: "yy", label: "x₂²", hint: "x₂ squared: big at both the top and bottom.", f: (_x, y) => (y * s) ** 2 });
features.register({ id: "xy", label: "x₁x₂", hint: "x₁ × x₂: positive top-right and bottom-left, negative elsewhere. Solves XOR on its own.", f: (x, y) => x * y * s * s });
features.register({ id: "sinx", label: "sin x₁", hint: "A wave from left to right: vertical stripes.", f: (x) => Math.sin(x * 0.8) });
features.register({ id: "siny", label: "sin x₂", hint: "A wave from bottom to top: horizontal stripes.", f: (_x, y) => Math.sin(y * 0.8) });
features.register({ id: "r", label: "‖x‖", hint: "Distance from the center. Solves circles and rings almost on its own.", f: (x, y) => Math.hypot(x, y) * s });

export interface SplitDataset {
  train: Point[];
  test: Point[];
}

export function makeDataset(id: string, n: number, noise: number, trainRatio: number, seed: number): SplitDataset {
  const rng = createRng(seed);
  const points = datasets2d.get(id).generate(n, noise, rng);
  for (let i = points.length - 1; i > 0; i -= 1) {
    const j = rng.int(i + 1);
    [points[i], points[j]] = [points[j], points[i]];
  }
  const cut = Math.round(points.length * trainRatio);
  return { train: points.slice(0, cut), test: points.slice(cut) };
}
