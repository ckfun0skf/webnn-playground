import { create } from "zustand";
import { createJSONStorage, persist } from "zustand/middleware";
import { BUILTINS, CUSTOM_TEMPLATE } from "../../workflow/builtins";
import { connect, removeNode, type ComponentShape, type NodeDoc, type PortRef, type Workflow } from "../../workflow/graph";
import type { FromWorker, GradientSettings, ToWorker } from "../../workflow/protocol";
import type { BuildReport, EvolutionSettings, Generation, LiveTick, Method, NodeViews, Weights } from "../../workflow/runtime";
import { defaultProps, type ComponentModule, type PropValue } from "../../workflow/sdk";
import { resolveSources } from "../../workflow/sources";
import { TEMPLATES } from "../../workflow/templates";
import { formatNumber } from "../../ui/controls";
import { loadApplied, saveApplied, type Applied } from "./applied";
import { loadAsset } from "../../library/store";
import { KEY_CHANNEL, ScreenFeed, practiceGameUrl } from "./screen";

/*
 * The Lab's state: the workflow you're building (kept between visits), what the worker made of
 * it, and the training run. Every change to the workflow rebuilds it in the worker, shortly after.
 */

export interface LabState {
  flow: Workflow;
  /** Ports and settings of your own components, as their code declares them. */
  shapes: Record<string, ComponentShape>;
  shapeErrors: Record<string, string>;
  /** Goes up when a whole other workflow is opened, for the canvas to fit it in view. */
  opened: number;
  selected: string | null;
  report: BuildReport | null;
  /** Each component's pictures, by node id: in training, or in the workflow as it runs. */
  views: Record<string, NodeViews>;
  building: boolean;
  training: boolean;
  method: Method;
  gradient: GradientSettings;
  evolution: EvolutionSettings;
  /** Error by step (gradient descent). */
  loss: { x: number[]; y: number[] };
  /** Best and average score by generation (neuroevolution). */
  scores: { x: number[]; best: number[]; mean: number[] };
  stopped: string | null;
  /** Steps or generations to stop training at; 0: until paused. */
  stopAfter: number;
  /** Show the training as it goes: the best player's games, and the weights on the cards. */
  watch: boolean;
  /** Training speed by method; 0: full (see `train` in the protocol). */
  pace: Record<Method, number>;
  /** Which half of the panel is open. */
  tab: "train" | "run";
  /** What training has come to, waiting to be applied to the workflow (or applied already). */
  result: { label: string; applied: boolean } | null;
  /** The weights the workflow itself holds; null: untrained. */
  applied: Applied | null;
  /** The population's best player at its game, shown frame by frame while it trains. */
  replay: { frame: unknown; generation: number; score: number; champion: boolean } | null;
  /** The workflow running in its world. */
  run: { on: boolean; frame: unknown; scores: number[]; speed: number };
  /** Live: the screen you share and what the workflow does with it. */
  live: LiveState;

  load(templateId: string): void;
  addNode(type: string, x: number, y: number): void;
  moveNode(id: string, x: number, y: number): void;
  setProp(id: string, key: string, value: PropValue): void;
  /** Names a component on the canvas; an empty name goes back to the component's own. */
  rename(id: string, name: string): void;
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
  setStopAfter(n: number): void;
  setWatch(on: boolean): void;
  setPace(n: number): void;
  setTab(t: "train" | "run"): void;
  /** Puts the trained weights into the workflow on the canvas. */
  apply(): Promise<void>;
  /** Takes the workflow back to untrained weights. */
  forget(): void;
  startRun(): void;
  stopRun(): void;
  setSpeed(fps: number): void;
  shareScreen(): Promise<void>;
  stopSharing(): void;
  openGame(): void;
  /** The workflow's own weights. */
  weights(): Promise<Weights>;
  /** Opens a saved workflow with its weights. */
  open(flow: Workflow, weights: Weights): void;
}

export interface LiveState {
  sharing: boolean;
  /** What the workflow sees, as the feed's pixels. */
  sees: Float32Array | null;
  tick: LiveTick | null;
  /** Scores of the games played so far, most recent last. */
  games: number[];
  error: string | null;
}

const NO_LIVE: LiveState = { sharing: false, sees: null, tick: null, games: [], error: null };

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
      const { applied } = s;
      // A component changed since: the weights that still fit stay, the rest start untrained.
      const total = applied ? Object.keys(applied.weights).length : 0;
      if (applied && !m.kept) saveApplied(null);
      const settings = m.report.plays?.settings ?? [];
      const world = Object.fromEntries(settings.map((x) => [x.key, Math.min(x.max, Math.max(x.min, s.evolution.world?.[x.key] ?? x.default))]));
      set({
        applied: applied && m.kept ? (m.kept < total && !applied.label.endsWith(CHANGED) ? { ...applied, label: applied.label + CHANGED } : applied) : null,
        evolution: { ...s.evolution, world },
      });
      set({ views: {}, report: m.report, building: false, training: false, method: m.report.methods.includes(s.method) ? s.method : (m.report.methods[0] ?? s.method) });
      inflight = false;
      pace();
    } else if (m.type === "progress") {
      const { loss } = useLab.getState();
      // Keep the chart light: past 1500 points, keep every other one.
      const thin = loss.x.length > 1500;
      const xs = thin ? loss.x.filter((_, i) => i % 2 === 0) : loss.x;
      const ys = thin ? loss.y.filter((_, i) => i % 2 === 0) : loss.y;
      set({ loss: { x: [...xs, m.steps], y: [...ys, m.loss] }, result: { label: `error ${formatNumber(m.loss)} after ${m.steps.toLocaleString()} steps`, applied: false } });
    } else if (m.type === "generation") {
      set(bred(useLab.getState(), m.generation));
    } else if (m.type === "replay") {
      queueReplay(m);
    } else if (m.type === "frame") {
      if (m.build === buildNo) set((s) => (s.run.on ? { run: { ...s.run, frame: m.frame } } : s));
    } else if (m.type === "game") {
      if (m.build === buildNo) set((s) => (s.run.on ? { run: { ...s.run, scores: [...s.run.scores.slice(-49), m.score] } } : s));
    } else if (m.type === "views") {
      // The cards show the copy in training while it trains, and the workflow itself otherwise.
      if (m.build === buildNo && (m.of === "training") === useLab.getState().training) set({ views: m.views });
    } else if (m.type === "stopped") {
      set((s) => ({ training: false, stopped: m.error ?? null, run: { ...s.run, on: false } }));
    } else if (m.type === "ticked") {
      inflight = false;
      ticked(m.tick, m.error);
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

const CHANGED = " (changed since)";

/** A generation's scores on the chart, and the champion so far as the result. */
function bred(s: LabState, g: Generation): Partial<LabState> {
  const { scores } = s;
  const before = Math.max(-Infinity, ...scores.best);
  return {
    scores: { x: [...scores.x, g.generation], best: [...scores.best, g.best], mean: [...scores.mean, g.mean] },
    result: s.result && g.bestEver <= before ? s.result : { label: `champion of generation ${g.generation} · score ${formatNumber(g.bestEver)}`, applied: false },
  };
}

/* ------------------------------------------------------------------ */
/* Replays: generations go by faster than a game can be watched, so    */
/* one plays through to its end, then the latest one takes over.       */
/* ------------------------------------------------------------------ */

type Replay = Extract<FromWorker, { type: "replay" }>;
let nextReplay: Replay | null = null;
let replaying: Replay | null = null;
let replayAt = 0;
let replayTimer = 0;
const REPLAY_TICK = 50;
/** Frames shown of a long game when no speed was picked: about 6 seconds' worth. */
const REPLAY_FRAMES = 110;

function queueReplay(r: Replay) {
  if (!r.frames.length || !useLab.getState().watch) return;
  nextReplay = r;
  // Training stopped: straight to the champion.
  if (r.champion) replaying = null;
  if (!replayTimer) replayTimer = window.setInterval(stepReplay, REPLAY_TICK);
}

function stepReplay() {
  // The last frame stays a moment.
  if (!replaying || replayAt >= replaying.frames.length + 6) {
    replaying = nextReplay ?? replaying;
    replayAt = 0;
  }
  const r = replaying!;
  if (replayAt < r.frames.length + 4) useLab.setState({ replay: { frame: r.frames[Math.min(Math.floor(replayAt), r.frames.length - 1)], generation: r.generation, score: r.score, champion: r.champion } });
  replayAt += replayAt < r.frames.length ? (r.fps ? (r.fps * REPLAY_TICK) / 1000 : Math.max(1, r.frames.length / REPLAY_FRAMES)) : 1;
}

function endReplay() {
  clearInterval(replayTimer);
  replayTimer = 0;
  nextReplay = replaying = null;
  replayAt = 0;
  useLab.setState({ replay: null });
}

/** Every component the Lab knows: the built-in ones and yours. */
export function modulesFor(shapes: Record<string, ComponentShape>): Record<string, ComponentModule> {
  const out: Record<string, ComponentModule> = Object.fromEntries(Object.entries(BUILTINS).map(([k, v]) => [k, v.module]));
  for (const [k, s] of Object.entries(shapes)) out[k] = { ...s, create: () => ({ outputs: {} }) };
  return out;
}

export const shapeOf = (type: string, shapes: Record<string, ComponentShape>): ComponentShape | undefined => BUILTINS[type]?.module ?? shapes[type];

/* ------------------------------------------------------------------ */
/* Live: a shared screen, frame by frame                               */
/* ------------------------------------------------------------------ */

let feed: ScreenFeed | null = null;
let frameTimer = 0;
let inflight = false;
let started = 0;
let keys: BroadcastChannel | null = null;

/** Sends the next frame to the worker, unless the last one is still being worked on. */
function frame() {
  const { report, building, training, evolution, run } = useLab.getState();
  const live = report?.live;
  if (!feed || !live || building || inflight) return;
  const pixels = feed.grab(live.width, live.height);
  if (!pixels) return;
  useLab.setState((s) => ({ live: { ...s.live, sees: pixels } }));
  if (!training && !run.on) return;
  inflight = true;
  send({ type: "tick", pixels, time: (performance.now() - started) / 1000, evolve: training && live.scored ? evolution : null });
}

function ticked(tick: LiveTick | undefined, error?: string) {
  const set = useLab.setState;
  if (error) {
    set((s) => ({ training: false, live: { ...s.live, error } }));
    return;
  }
  if (!tick) return;
  keys ??= new BroadcastChannel(KEY_CHANNEL);
  const playing = useLab.getState().training || useLab.getState().run.on;
  keys.postMessage({ key: playing && tick.key && tick.key !== "-" ? tick.key : null });
  if (!playing) return;
  const g = tick.generation;
  set((s) => ({
    live: { ...s.live, tick, error: null, games: tick.ended !== undefined ? [...s.live.games.slice(-59), tick.ended] : s.live.games },
    ...(g ? bred(s, g) : {}),
  }));
}

/** Frames go at the rate the shared-screen component asks for. */
function pace() {
  clearInterval(frameTimer);
  const fps = useLab.getState().report?.live?.fps;
  if (feed && fps) frameTimer = window.setInterval(frame, 1000 / fps);
}

let timer = 0;
function rebuild() {
  clearTimeout(timer);
  useLab.setState({ building: true });
  timer = window.setTimeout(async () => {
    const { flow, shapes } = useLab.getState();
    const build = ++buildNo;
    const sources = await resolveSources(flow, modulesFor(shapes), loadAsset);
    if (build !== buildNo) return;
    endReplay();
    useLab.setState((s) => ({ loss: { x: [], y: [] }, scores: { x: [], best: [], mean: [] }, result: null, stopped: null, run: { ...s.run, on: false, frame: null, scores: [] }, live: { ...s.live, tick: null, games: [] } }));
    send({ type: "build", flow, sources, seed: 1, build, weights: useLab.getState().applied?.weights });
  }, 250);
}

async function inspect(code: string): Promise<{ shape?: ComponentShape; error?: string }> {
  const r = (await request({ type: "inspect", id: ++requests, code })) as Extract<FromWorker, { type: "inspected" }>;
  return r;
}

/* ------------------------------------------------------------------ */
/* The store                                                           */
/* ------------------------------------------------------------------ */

type Kept = Pick<LabState, "flow" | "method" | "gradient" | "evolution" | "watch" | "pace">;

/** Writes only when something it keeps has changed, not on every frame of a game. */
const plain = createJSONStorage<Kept>(() => localStorage)!;
let written: Kept | null = null;
const onlyChanges: typeof plain = {
  ...plain,
  setItem(name, value) {
    const k = value.state;
    if (written && written.flow === k.flow && written.method === k.method && written.gradient === k.gradient && written.evolution === k.evolution && written.watch === k.watch && written.pace === k.pace) return;
    written = k;
    return plain.setItem(name, value);
  },
};

const startFlow = (): Workflow => structuredClone(TEMPLATES[0].flow);

export const useLab = create<LabState>()(
  persist(
    (set, get) => {
      const halt = () => {
        get().pause();
        get().stopRun();
      };
      const edit = (f: (flow: Workflow) => Workflow) => {
        halt();
        set({ flow: f(get().flow) });
        rebuild();
      };
      return {
        flow: startFlow(),
        shapes: {},
        shapeErrors: {},
        opened: 0,
        selected: null,
        report: null,
        views: {},
        building: true,
        training: false,
        method: "gradient",
        gradient: { batch: 32, lr: 0.005 },
        evolution: { population: 30, rate: 0.1, strength: 0.4, elites: 3 },
        loss: { x: [], y: [] },
        scores: { x: [], best: [], mean: [] },
        stopped: null,
        stopAfter: 0,
        watch: true,
        pace: { gradient: 0, evolution: 0 },
        tab: "train",
        result: null,
        applied: null,
        replay: null,
        run: { on: false, frame: null, scores: [], speed: 12 },
        live: NO_LIVE,

        load(id) {
          halt();
          saveApplied(null);
          const t = TEMPLATES.find((x) => x.id === id)!;
          set((s) => ({ flow: structuredClone(t.flow), selected: null, shapes: {}, shapeErrors: {}, applied: null, tab: "train", stopAfter: 0, opened: s.opened + 1, gradient: { batch: t.batch ?? s.gradient.batch, lr: t.lr ?? s.gradient.lr } }));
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
        rename: (id, name) => set((s) => ({ flow: { ...s.flow, nodes: s.flow.nodes.map((n) => (n.id === id ? { ...n, name: name.trim() || undefined } : n)) } })),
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
          set({ method, stopAfter: 0 });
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
          get().stopRun();
          set({ training: true, stopped: null, tab: "train" });
          // Live workflows learn as frames arrive; the rest train in the worker's own loop.
          if (s.method === "evolution" && s.report.live) return;
          send({ type: "train", method: s.method, gradient: s.gradient, evolution: s.evolution, stopAfter: s.stopAfter, watch: s.watch, pace: s.pace[s.method] });
        },
        pause() {
          if (!get().training) return;
          set({ training: false });
          send({ type: "pause" });
        },
        restart() {
          halt();
          endReplay();
          send({ type: "reset", seed: 2 + Math.floor(Math.random() * 1e6) });
          set({ loss: { x: [], y: [] }, scores: { x: [], best: [], mean: [] }, result: null, stopped: null });
        },
        setStopAfter(stopAfter) {
          set({ stopAfter });
          if (get().training) get().train();
        },
        setWatch(watch) {
          set({ watch });
          if (!watch) endReplay();
          if (get().training) get().train();
        },
        setPace(n) {
          set((s) => ({ pace: { ...s.pace, [s.method]: n } }));
          if (get().training) get().train();
        },
        setTab: (tab) => set({ tab }),
        async apply() {
          const { result } = get();
          const build = buildNo;
          const r = (await request({ type: "apply", id: ++requests })) as Extract<FromWorker, { type: "reply" }>;
          if (build !== buildNo) return;
          if (r.error || !r.weights || !result) {
            set({ stopped: r.error ?? "Nothing to apply yet." });
            return;
          }
          const applied: Applied = { label: result.label, weights: r.weights };
          saveApplied(applied);
          set((s) => ({ applied, result: s.result && { ...s.result, applied: s.result.label === result.label } }));
        },
        forget() {
          halt();
          saveApplied(null);
          set({ applied: null });
          rebuild();
        },
        startRun() {
          const { report, run, evolution } = get();
          if (!report?.plays && !report?.live) return;
          get().pause();
          set({ run: { ...run, on: true, scores: [] }, tab: "run", stopped: null });
          if (report.plays) send({ type: "run", world: evolution.world ?? {}, speed: run.speed });
        },
        stopRun() {
          if (!get().run.on) return;
          set((s) => ({ run: { ...s.run, on: false } }));
          keys?.postMessage({ key: null });
          send({ type: "stop" });
        },
        setSpeed(speed) {
          set((s) => ({ run: { ...s.run, speed } }));
          send({ type: "speed", speed });
        },
        async ask(kind: "answer" | "write", text: string) {
          const id = ++requests;
          const r = (await request(kind === "answer" ? { type: "answer", id, question: text } : { type: "write", id, prompt: text, length: 160, temperature: 0.8 })) as Extract<FromWorker, { type: "reply" }>;
          if (r.error) throw new Error(r.error);
          return r.text ?? "";
        },
        async shareScreen() {
          try {
            feed?.stop();
            feed = await ScreenFeed.start(() => get().stopSharing());
            started = performance.now();
            set((s) => ({ live: { ...s.live, sharing: true, error: null } }));
            pace();
          } catch (e) {
            const denied = e instanceof DOMException && e.name === "NotAllowedError";
            set((s) => ({ live: { ...s.live, sharing: false, error: denied ? null : e instanceof Error ? e.message : String(e) } }));
          }
        },
        stopSharing() {
          feed?.stop();
          feed = null;
          clearInterval(frameTimer);
          keys?.postMessage({ key: null });
          if (get().report?.live) halt();
          set((s) => ({ live: { ...s.live, sharing: false, sees: null, tick: null } }));
        },
        openGame() {
          window.open(practiceGameUrl(), "webnn-practice-game", "popup,width=420,height=520");
        },
        async weights() {
          const r = (await request({ type: "weights", id: ++requests })) as Extract<FromWorker, { type: "reply" }>;
          if (r.error || !r.weights) throw new Error(r.error ?? "No weights to save.");
          return r.weights;
        },
        open(flow, weights) {
          halt();
          const applied: Applied = { label: "opened from the library", weights };
          saveApplied(applied);
          set((s) => ({ flow: structuredClone(flow), selected: null, shapes: {}, shapeErrors: {}, applied, tab: "run", opened: s.opened + 1 }));
          void startLab();
        },
      };
    },
    {
      name: "webnn-playground/lab",
      version: 1,
      storage: onlyChanges,
      partialize: (s) => ({ flow: s.flow, method: s.method, gradient: s.gradient, evolution: s.evolution, watch: s.watch, pace: s.pace }),
    },
  ),
);

/** Starts the worker on the saved workflow: your components' ports first, then the build. */
export async function startLab() {
  const { flow, applied } = useLab.getState();
  if (!applied) useLab.setState({ applied: loadApplied() });
  for (const c of flow.custom) {
    const r = await inspect(c.code);
    useLab.setState((s) => ({ shapes: r.shape ? { ...s.shapes, [`custom:${c.id}`]: r.shape } : s.shapes, shapeErrors: r.error ? { ...s.shapeErrors, [`custom:${c.id}`]: r.error } : s.shapeErrors }));
  }
  rebuild();
}
