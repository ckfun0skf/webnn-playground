/// <reference lib="webworker" />
import { builtinModules } from "./builtins";
import type { ComponentShape } from "./graph";
import type { FromWorker, ToWorker } from "./protocol";
import { Runtime, type Loader } from "./runtime";
import type { ComponentModule } from "./sdk";

/*
 * The Lab's worker: your components' code runs here, away from the page, so a slow or broken
 * component can't freeze it. Builds the workflow, trains it in slices (so messages get through
 * between them), and answers, writes or plays on request.
 */

const post = (m: FromWorker) => (self as unknown as Worker).postMessage(m);

const load: Loader = async (code) => {
  const url = URL.createObjectURL(new Blob([code], { type: "text/javascript" }));
  try {
    return await import(/* @vite-ignore */ url);
  } finally {
    URL.revokeObjectURL(url);
  }
};

const shapeOf = (m: ComponentModule): ComponentShape => ({ label: m.label, category: m.category, summary: m.summary, inputs: m.inputs, outputs: m.outputs, props: m.props });

async function loadComponent(code: string): Promise<ComponentModule> {
  const m = (await load(code)).default as ComponentModule | undefined;
  if (!m || typeof m.create !== "function" || !Array.isArray(m.inputs) || !Array.isArray(m.outputs)) throw new Error("The code must `export default` a component with inputs, outputs, props and create().");
  return { ...m, props: m.props ?? {}, summary: m.summary ?? "", category: m.category ?? "custom" };
}

/**
 * Lets waiting messages (Pause, a question) through before the next slice. A message to itself
 * rather than setTimeout, which browsers slow to once a second in background tabs.
 */
const yieldNow = () =>
  new Promise<void>((resolve) => {
    const ch = new MessageChannel();
    ch.port1.onmessage = () => resolve();
    ch.port2.postMessage(0);
  });

/** The workflow, with its own weights: what asking, writing and running use. */
let rt: Runtime | null = null;
/** A copy in training. Its weights reach the workflow only when they are applied. */
let trainer: Runtime | null = null;
/** Builds a copy of the workflow (set by each build). */
let copy: ((seed: number) => Promise<Runtime>) | null = null;
/** Set by a reset: the next copy starts from new random weights instead of the workflow's. */
let freshSeed: number | null = null;
let build = 0;
let viewedAt = 0;

const message = (e: unknown) => (e instanceof Error ? e.message : String(e));
const wait = (ms: number) => new Promise((r) => setTimeout(r, ms));
const randomSeed = () => Math.floor(Math.random() * 1e6);

/** Sends the components' pictures, at most every `gap` ms (0: now). */
function sendViews(of: "training" | "workflow", gap = 400, last = false) {
  const from = of === "training" ? trainer : rt;
  if (!from?.viewing) return;
  const now = performance.now();
  if (now - viewedAt < gap) return;
  viewedAt = now;
  post({ type: "views", build, of, views: from.views(last) });
}

/* Training ---------------------------------------------------------------- */

let running: Extract<ToWorker, { type: "train" }> | null = null;
let token = 0;
/** Steps or generations since Train was pressed. */
let count = 0;
let replayedAt = 0;
let champion = { generation: 0, score: 0 };

async function getTrainer(): Promise<Runtime> {
  if (trainer) return trainer;
  const [from, seed] = [copy, freshSeed];
  const made = await from!(seed ?? 1);
  // Rebuilt or reset meanwhile: this copy is of something that's gone.
  if (copy !== from || freshSeed !== seed) return getTrainer();
  if (trainer) return trainer;
  if (freshSeed === null) made.setWeights(rt!.weights());
  champion = { generation: 0, score: 0 };
  return (trainer = made);
}

/** After training stops: the champion's game to watch, and the workflow's own pictures again. */
async function settle(was: Extract<ToWorker, { type: "train" }> | null) {
  const world = was?.evolution.world;
  if (was?.method === "evolution" && was.watch && trainer && champion.generation) {
    const { frames } = await trainer.play(randomSeed(), { record: true, world });
    post({ type: "replay", ...champion, champion: true, frames });
  }
  sendViews("workflow", 0);
}

/** Waits, unless training is stopped or its settings change first. */
async function pause(ms: number, t: number) {
  const was = running;
  const end = performance.now() + ms;
  while (t === token && running === was && performance.now() < end) await wait(Math.min(50, Math.max(0, end - performance.now())));
}

async function loop(t: number) {
  if (t !== token || !running || !rt) return;
  try {
    const tr = await getTrainer();
    if (t !== token || !running) return;
    const { method, stopAfter, watch, pace } = running;
    const left = () => stopAfter <= 0 || count < stopAfter;
    if (method === "gradient") {
      const start = performance.now();
      let loss = NaN;
      let done = 0;
      do {
        loss = tr.trainStep(running.gradient.batch, running.gradient.lr);
        count += 1;
      } while (left() && (pace ? (done += 1) < pace / 20 : performance.now() - start < 50));
      if (!Number.isFinite(loss)) throw new Error("The error became infinite: start over with a smaller learning rate.");
      post({ type: "progress", steps: tr.steps, loss });
      if (watch) sendViews("training", pace ? 60 : 400);
      if (pace) await pause((Math.max(1, done) / pace) * 1000, t);
    } else {
      // A game to watch every so often: far more generations go by than anyone could see.
      const every = watch && pace > 0;
      const show = every || (watch && performance.now() - replayedAt > 700);
      const { frames, ...g } = await tr.evolve(running.evolution, show);
      count += 1;
      if (g.bestEver > champion.score || !champion.generation) champion = { generation: g.generation, score: g.bestEver };
      post({ type: "generation", generation: g });
      if (frames) {
        replayedAt = performance.now();
        post({ type: "replay", generation: g.generation, score: g.best, champion: false, frames, fps: every ? pace : undefined });
      }
      if (watch) sendViews("training", every ? 0 : 400);
      // Watched one by one: the next generation waits for this one's game to end.
      if (every && frames) await pause((frames.length / pace) * 1000 + 450, t);
    }
    await yieldNow();
    if (t !== token || !running) return;
    if (!left()) {
      const was = running;
      running = null;
      post({ type: "stopped" });
      await settle(was);
      return;
    }
    void loop(t);
  } catch (e) {
    if (t !== token) return;
    running = null;
    post({ type: "stopped", error: message(e) });
    sendViews("workflow", 0);
  }
}

/* Running ----------------------------------------------------------------- */

let runToken = 0;
let speed = 12;

/** The workflow plays its world, game after game, for someone to watch. */
async function runGames(t: number, world: Record<string, number>) {
  const on = rt;
  try {
    while (t === runToken && on && on === rt) {
      const { fitness } = await on.play(randomSeed(), {
        world,
        onFrame: async (frame) => {
          if (t !== runToken) return false;
          post({ type: "frame", build, frame });
          sendViews("workflow", 60, true);
          await wait(1000 / speed);
          return t === runToken;
        },
      });
      if (t !== runToken) return;
      post({ type: "game", build, score: fitness });
      await wait(900);
    }
  } catch (e) {
    if (t === runToken) post({ type: "stopped", error: message(e) });
  }
}

self.onmessage = async (event: MessageEvent<ToWorker>) => {
  const m = event.data;
  const reply = (id: number, f: () => Promise<Omit<Extract<FromWorker, { type: "reply" }>, "type" | "id">> | Omit<Extract<FromWorker, { type: "reply" }>, "type" | "id">) =>
    Promise.resolve()
      .then(f)
      .then((r) => post({ type: "reply", id, ...r }))
      .catch((e) => post({ type: "reply", id, error: message(e) }));

  if (m.type === "build") {
    token += 1;
    runToken += 1;
    running = null;
    trainer = null;
    freshSeed = null;
    const modules = builtinModules();
    for (const c of m.flow.custom)
      modules[`custom:${c.id}`] = await loadComponent(c.code).catch(
        (e): ComponentModule => ({ label: "Your component", category: "custom", summary: "", inputs: [], outputs: [], props: {}, create: () => { throw new Error(`Its code has an error: ${message(e)}`); } }),
      );
    const next = new Runtime(m.flow, modules, m.sources, load, m.seed);
    const report = await next.build();
    const kept = m.weights ? next.setWeights(m.weights) : 0;
    rt = next;
    build = m.build;
    copy = async (seed) => {
      const c = new Runtime(m.flow, modules, m.sources, load, seed);
      await c.build();
      return c;
    };
    post({ type: "built", build: m.build, report, kept });
    sendViews("workflow", 0);
  } else if (m.type === "inspect") {
    try {
      post({ type: "inspected", id: m.id, shape: shapeOf(await loadComponent(m.code)) });
    } catch (e) {
      post({ type: "inspected", id: m.id, error: message(e) });
    }
  } else if (m.type === "train") {
    runToken += 1;
    if (running) running = m; // New settings for the training under way.
    else {
      running = m;
      count = 0;
      token += 1;
      void loop(token);
    }
  } else if (m.type === "pause") {
    const was = running;
    running = null;
    token += 1;
    await settle(was);
  } else if (m.type === "reset") {
    running = null;
    token += 1;
    trainer = null;
    freshSeed = m.seed;
    sendViews("workflow", 0);
  } else if (m.type === "apply") {
    reply(m.id, () => {
      if (!trainer) throw new Error("Nothing has been trained yet.");
      const weights = trainer.weights();
      rt!.setWeights(weights);
      if (!running) sendViews("workflow", 0);
      return { weights };
    });
  } else if (m.type === "run") {
    speed = m.speed;
    runToken += 1;
    void runGames(runToken, m.world);
  } else if (m.type === "speed") {
    speed = m.speed;
  } else if (m.type === "stop") {
    runToken += 1;
  } else if (m.type === "answer") {
    reply(m.id, () => {
      const text = rt!.answer(m.question);
      // Its pictures show this very question passing through.
      sendViews("workflow", 0, true);
      return { text };
    });
  } else if (m.type === "write") {
    reply(m.id, () => ({ text: rt!.write(m.prompt, m.length, m.temperature) }));
  } else if (m.type === "weights") {
    reply(m.id, () => ({ weights: rt!.weights() }));
  } else if (m.type === "tick") {
    try {
      const on = m.evolve ? await getTrainer() : rt;
      post({ type: "ticked", tick: on?.tick(m.pixels, m.time, m.evolve) });
      sendViews(m.evolve ? "training" : "workflow", m.evolve ? 400 : 100, true);
    } catch (e) {
      post({ type: "ticked", error: message(e) });
    }
  }
};
