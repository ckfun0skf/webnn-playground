import { create } from "zustand";
import { persist } from "zustand/middleware";
import { BUILTINS, CUSTOM_TEMPLATE } from "../../workflow/builtins";
import { connect, removeNode, type ComponentShape, type NodeDoc, type PortRef, type Workflow } from "../../workflow/graph";
import type { FromWorker, GradientSettings, ToWorker } from "../../workflow/protocol";
import type { BuildReport, EvolutionSettings, Method } from "../../workflow/runtime";
import { defaultProps, type ComponentModule, type PropValue } from "../../workflow/sdk";
import { resolveSources } from "../../workflow/sources";
import { TEMPLATES } from "../../workflow/templates";
import { loadAsset } from "../../library/store";

/*
 * The Lab's state: the workflow you're building (kept between visits), what the worker made of
 * it, and the training run. Every change to the workflow rebuilds it in the worker, shortly after.
 */

export interface LabState {
  flow: Workflow;
  /** Ports and settings of your own components, as their code declares them. */
  shapes: Record<string, ComponentShape>;
  shapeErrors: Record<string, string>;
  selected: string | null;
  report: BuildReport | null;
  building: boolean;
  training: boolean;
  method: Method;
  gradient: GradientSettings;
  evolution: EvolutionSettings;
  /** Error by step (gradient descent). */
  loss: { x: number[]; y: number[] };
  /** Best and average score by generation (neuroevolution). */
  scores: { x: number[]; best: number[]; mean: number[] };
  frames: unknown[] | null;
  stopped: string | null;

  load(templateId: string): void;
  addNode(type: string, x: number, y: number): void;
  moveNode(id: string, x: number, y: number): void;
  setProp(id: string, key: string, value: PropValue): void;
  deleteNode(id: string): void;
  connect(from: PortRef, to: PortRef): void;
  disconnect(wireId: string): void;
  select(id: string | null): void;
  newComponent(from?: string): Promise<string>;
  saveComponent(id: string, code: string): Promise<string | null>;
  setMethod(m: Method): void;
  setGradient(g: Partial<GradientSettings>): void;
  setEvolution(e: Partial<EvolutionSettings>): void;
  train(): void;
  pause(): void;
  restart(): void;
  ask(kind: "answer" | "write", text: string): Promise<string>;
  play(): Promise<unknown[]>;
}

let seq = 0;
const newId = (p: string) => `${p}${Date.now().toString(36)}${(seq++).toString(36)}`;

/* ------------------------------------------------------------------ */
/* The worker                                                          */
/* ------------------------------------------------------------------ */

let worker: Worker | null = null;
let requests = 0;
const pending = new Map<number, (m: FromWorker) => void>();
let buildNo = 0;

function getWorker(): Worker {
  if (worker) return worker;
  worker = new Worker(new URL("../../workflow/worker.ts", import.meta.url), { type: "module", name: "lab-workflow" });
  worker.onmessage = (e: MessageEvent<FromWorker>) => {
    const m = e.data;
    if ("id" in m && pending.has(m.id)) {
      pending.get(m.id)!(m);
      pending.delete(m.id);
      return;
    }
    const set = useLab.setState;
    if (m.type === "built") {
      if (m.build !== buildNo) return;
      const s = useLab.getState();
      set({ report: m.report, building: false, training: false, method: m.report.methods.includes(s.method) ? s.method : (m.report.methods[0] ?? s.method) });
    } else if (m.type === "progress") {
      const { loss } = useLab.getState();
      // Keep the chart light: past 1500 points, keep every other one.
      const thin = loss.x.length > 1500;
      const xs = thin ? loss.x.filter((_, i) => i % 2 === 0) : loss.x;
      const ys = thin ? loss.y.filter((_, i) => i % 2 === 0) : loss.y;
      set({ loss: { x: [...xs, m.steps], y: [...ys, m.loss] } });
    } else if (m.type === "generation") {
      const { scores } = useLab.getState();
      const g = m.generation;
      set({ scores: { x: [...scores.x, g.generation], best: [...scores.best, g.best], mean: [...scores.mean, g.mean] }, frames: g.frames ?? null });
    } else if (m.type === "stopped") {
      set({ training: false, stopped: m.error ?? null });
    }
  };
  return worker;
}

const send = (m: ToWorker) => getWorker().postMessage(m);

function request(m: ToWorker & { id: number }): Promise<FromWorker> {
  return new Promise((resolve) => {
    pending.set(m.id, resolve);
    send(m);
  });
}

/** Every component the Lab knows: the built-in ones and yours. */
export function modulesFor(shapes: Record<string, ComponentShape>): Record<string, ComponentModule> {
  const out: Record<string, ComponentModule> = Object.fromEntries(Object.entries(BUILTINS).map(([k, v]) => [k, v.module]));
  for (const [k, s] of Object.entries(shapes)) out[k] = { ...s, create: () => ({ outputs: {} }) };
  return out;
}

export const shapeOf = (type: string, shapes: Record<string, ComponentShape>): ComponentShape | undefined => BUILTINS[type]?.module ?? shapes[type];

let timer = 0;
function rebuild() {
  clearTimeout(timer);
  useLab.setState({ building: true });
  timer = window.setTimeout(async () => {
    const { flow, shapes } = useLab.getState();
    const build = ++buildNo;
    const sources = await resolveSources(flow, modulesFor(shapes), loadAsset);
    if (build !== buildNo) return;
    useLab.setState({ loss: { x: [], y: [] }, scores: { x: [], best: [], mean: [] }, frames: null, stopped: null });
    send({ type: "build", flow, sources, seed: 1, build });
  }, 250);
}

async function inspect(code: string): Promise<{ shape?: ComponentShape; error?: string }> {
  const r = (await request({ type: "inspect", id: ++requests, code })) as Extract<FromWorker, { type: "inspected" }>;
  return r;
}

/* ------------------------------------------------------------------ */
/* The store                                                           */
/* ------------------------------------------------------------------ */

const startFlow = (): Workflow => structuredClone(TEMPLATES[0].flow);

export const useLab = create<LabState>()(
  persist(
    (set, get) => {
      const edit = (f: (flow: Workflow) => Workflow) => {
        get().pause();
        set({ flow: f(get().flow) });
        rebuild();
      };
      return {
        flow: startFlow(),
        shapes: {},
        shapeErrors: {},
        selected: null,
        report: null,
        building: true,
        training: false,
        method: "gradient",
        gradient: { batch: 32, lr: 0.005 },
        evolution: { population: 30, rate: 0.1, strength: 0.4, elites: 3 },
        loss: { x: [], y: [] },
        scores: { x: [], best: [], mean: [] },
        frames: null,
        stopped: null,

        load(id) {
          get().pause();
          const t = TEMPLATES.find((x) => x.id === id)!;
          set((s) => ({ flow: structuredClone(t.flow), selected: null, shapes: {}, shapeErrors: {}, gradient: { batch: t.batch ?? s.gradient.batch, lr: t.lr ?? s.gradient.lr } }));
          rebuild();
        },
        addNode(type, x, y) {
          const shape = shapeOf(type, get().shapes);
          if (!shape) return;
          const node: NodeDoc = { id: newId("n"), type, props: defaultProps(shape), x, y };
          edit((f) => ({ ...f, nodes: [...f.nodes, node] }));
          set({ selected: node.id });
        },
        moveNode: (id, x, y) => set((s) => ({ flow: { ...s.flow, nodes: s.flow.nodes.map((n) => (n.id === id ? { ...n, x, y } : n)) } })),
        setProp: (id, key, value) => edit((f) => ({ ...f, nodes: f.nodes.map((n) => (n.id === id ? { ...n, props: { ...n.props, [key]: value } } : n)) })),
        deleteNode(id) {
          edit((f) => removeNode(f, id));
          if (get().selected === id) set({ selected: null });
        },
        connect: (from, to) => edit((f) => connect(f, from, to, newId("w"))),
        disconnect: (wireId) => edit((f) => ({ ...f, wires: f.wires.filter((w) => w.id !== wireId) })),
        select: (selected) => set({ selected }),

        async newComponent(from) {
          const code = from ? (BUILTINS[from]?.code ?? CUSTOM_TEMPLATE) : CUSTOM_TEMPLATE;
          const id = newId("c");
          // A copy of a built-in becomes yours: it shows up under "Your components".
          const own = from ? code.replace(/category: "[a-z]+"/, 'category: "custom"').replace(/label: "([^"]+)"/, 'label: "My $1"') : code;
          set((s) => ({ flow: { ...s.flow, custom: [...s.flow.custom, { id, code: own }] } }));
          await get().saveComponent(id, own);
          return `custom:${id}`;
        },
        async saveComponent(id, code) {
          const type = `custom:${id}`;
          const r = await inspect(code);
          set((s) => ({
            flow: { ...s.flow, custom: s.flow.custom.map((c) => (c.id === id ? { ...c, code } : c)) },
            shapes: r.shape ? { ...s.shapes, [type]: r.shape } : s.shapes,
            shapeErrors: r.error ? { ...s.shapeErrors, [type]: r.error } : Object.fromEntries(Object.entries(s.shapeErrors).filter(([k]) => k !== type)),
          }));
          if (r.shape) rebuild();
          return r.error ?? null;
        },

        setMethod: (method) => {
          get().pause();
          set({ method });
        },
        setGradient: (g) => {
          set((s) => ({ gradient: { ...s.gradient, ...g } }));
          if (get().training) get().train();
        },
        setEvolution: (e) => {
          set((s) => ({ evolution: { ...s.evolution, ...e } }));
          if (get().training) get().train();
        },
        train() {
          const s = get();
          if (!s.report?.methods.includes(s.method)) return;
          set({ training: true, stopped: null });
          send({ type: "train", method: s.method, gradient: s.gradient, evolution: s.evolution });
        },
        pause() {
          if (!get().training) return;
          set({ training: false });
          send({ type: "pause" });
        },
        restart() {
          get().pause();
          rebuild();
        },
        async ask(kind: "answer" | "write", text: string) {
          const id = ++requests;
          const r = (await request(kind === "answer" ? { type: "answer", id, question: text } : { type: "write", id, prompt: text, length: 160, temperature: 0.8 })) as Extract<FromWorker, { type: "reply" }>;
          if (r.error) throw new Error(r.error);
          return r.text ?? "";
        },
        async play() {
          const r = (await request({ type: "play", id: ++requests })) as Extract<FromWorker, { type: "reply" }>;
          if (r.error) throw new Error(r.error);
          return r.frames ?? [];
        },
      };
    },
    {
      name: "webnn-playground/lab",
      version: 1,
      partialize: (s) => ({ flow: s.flow, method: s.method, gradient: s.gradient, evolution: s.evolution }),
    },
  ),
);

/** Starts the worker on the saved workflow: your components' ports first, then the build. */
export async function startLab() {
  const { flow } = useLab.getState();
  for (const c of flow.custom) {
    const r = await inspect(c.code);
    useLab.setState((s) => ({ shapes: r.shape ? { ...s.shapes, [`custom:${c.id}`]: r.shape } : s.shapes, shapeErrors: r.error ? { ...s.shapeErrors, [`custom:${c.id}`]: r.error } : s.shapeErrors }));
  }
  rebuild();
}
