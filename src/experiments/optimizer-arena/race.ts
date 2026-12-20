import { create } from "zustand";
import { optimizers, type Optimizer } from "../../core/optim";
import { defaultsOf } from "../../core/registry";
import { createRng, Tensor, type Rng } from "../../core/tensor";
import { evalSurface, surfaces, tensorAlg, type SurfaceDescriptor } from "./functions";

export const MAX_STEPS = 4000;

export interface Racer {
  id: string;
  color: string;
  label: string;
  x: Tensor;
  y: Tensor;
  optimizer: Optimizer;
  /** Interleaved path [x0, y0, x1, y1, ...]. */
  path: Float32Array;
  length: number;
  values: number[];
  diverged: boolean;
}

/** One race: every enabled optimizer descends the same surface from the same start. */
export class Race {
  readonly racers: Racer[];
  step = 0;
  private readonly rng: Rng;

  constructor(
    readonly surface: SurfaceDescriptor,
    readonly start: [number, number],
    configs: { id: string; hyper: Record<string, number | boolean> }[],
    seed = 1,
  ) {
    this.rng = createRng(seed);
    this.racers = configs.map((c) => {
      const d = optimizers.get(c.id);
      const x = new Tensor([start[0]], [1], true);
      const y = new Tensor([start[1]], [1], true);
      const path = new Float32Array((MAX_STEPS + 1) * 2);
      path[0] = start[0];
      path[1] = start[1];
      return {
        id: c.id,
        color: d.color,
        label: d.label,
        x,
        y,
        optimizer: d.create([x, y], c.hyper),
        path,
        length: 1,
        values: [evalSurface(surface, start[0], start[1])],
        diverged: false,
      };
    });
  }

  get finished(): boolean {
    return this.step >= MAX_STEPS || this.racers.every((r) => r.diverged);
  }

  advance(noise: number): void {
    if (this.finished) return;
    this.step += 1;
    const [x0, x1, y0, y1] = this.surface.domain;
    const span = Math.max(x1 - x0, y1 - y0);
    for (const r of this.racers) {
      if (r.diverged) continue;
      r.optimizer.zeroGrad();
      this.surface.f(tensorAlg, r.x, r.y).backward();
      if (noise > 0) {
        r.x.grad![0] += this.rng.normal() * noise * (1 + Math.abs(r.x.grad![0]));
        r.y.grad![0] += this.rng.normal() * noise * (1 + Math.abs(r.y.grad![0]));
      }
      r.optimizer.step();
      const px = r.x.data[0];
      const py = r.y.data[0];
      const v = evalSurface(this.surface, px, py);
      if (!Number.isFinite(v) || Math.abs(px - (x0 + x1) / 2) > span * 3 || Math.abs(py - (y0 + y1) / 2) > span * 3) {
        r.diverged = true;
        continue;
      }
      r.path[r.length * 2] = px;
      r.path[r.length * 2 + 1] = py;
      r.length += 1;
      r.values.push(v);
    }
  }
}

/* ------------------------------------------------------------------ */
/* UI state                                                            */
/* ------------------------------------------------------------------ */

export interface RacerSetting {
  enabled: boolean;
  hyper: Record<string, number | boolean>;
}

function settingsFor(surface: SurfaceDescriptor): Record<string, RacerSetting> {
  const enabledByDefault = new Set(["sgd", "momentum", "rmsprop", "adam"]);
  return Object.fromEntries(
    optimizers.list().map((o) => [
      o.id,
      { enabled: enabledByDefault.has(o.id), hyper: { ...defaultsOf(o.hyper), lr: surface.lr[o.id] ?? Number(o.hyper.lr?.default ?? 0.01) } },
    ]),
  );
}

interface ArenaState {
  surface: string;
  start: [number, number];
  settings: Record<string, RacerSetting>;
  noise: number;
  speed: number;
  running: boolean;
  view: "split" | "3d" | "2d";
  generation: number;
  setSurface(id: string): void;
  setStart(p: [number, number]): void;
  setRacer(id: string, patch: Partial<RacerSetting>): void;
  setUi(patch: Partial<Pick<ArenaState, "noise" | "speed" | "running" | "view">>): void;
  restart(): void;
}

const initial = surfaces.get("rosenbrock");

export const useArena = create<ArenaState>((set) => ({
  surface: initial.id,
  start: initial.start,
  settings: settingsFor(initial),
  noise: 0,
  speed: 2,
  running: false,
  view: "split",
  generation: 0,
  setSurface: (id) =>
    set((s) => {
      const surface = surfaces.get(id);
      const fresh = settingsFor(surface);
      const settings = Object.fromEntries(Object.entries(fresh).map(([k, v]) => [k, { ...v, enabled: s.settings[k]?.enabled ?? v.enabled }]));
      return { surface: id, start: surface.start, settings, generation: s.generation + 1 };
    }),
  setStart: (start) => set((s) => ({ start, generation: s.generation + 1 })),
  setRacer: (id, patch) =>
    set((s) => ({ settings: { ...s.settings, [id]: { ...s.settings[id], ...patch } }, generation: s.generation + 1 })),
  setUi: (patch) => set(patch),
  restart: () => set((s) => ({ generation: s.generation + 1 })),
}));

/** Shared mutable race instance read by the canvases each frame. */
export const arena = {
  race: null as Race | null,
  listeners: new Set<() => void>(),
  emit() {
    this.listeners.forEach((l) => l());
  },
};

export function buildRace(): Race {
  const s = useArena.getState();
  const configs = optimizers
    .list()
    .filter((o) => s.settings[o.id]?.enabled)
    .map((o) => ({ id: o.id, hyper: s.settings[o.id].hyper }));
  return new Race(surfaces.get(s.surface), s.start, configs);
}
