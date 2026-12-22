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

let rt: Runtime | null = null;
let build = 0;
let viewedAt = 0;

/** Sends the components' pictures, at most every `gap` ms (0: now). */
function sendViews(gap = 400) {
  if (!rt?.viewing) return;
  const now = performance.now();
  if (now - viewedAt < gap) return;
  viewedAt = now;
  post({ type: "views", build, views: rt.views() });
}
let running: Extract<ToWorker, { type: "train" }> | null = null;
let token = 0;

async function loop(t: number) {
  if (t !== token || !running || !rt) return;
  try {
    if (running.method === "gradient") {
      const start = performance.now();
      let loss = NaN;
      while (performance.now() - start < 50) loss = rt.trainStep(running.gradient.batch, running.gradient.lr);
      if (!Number.isFinite(loss)) throw new Error("The error became infinite: try a smaller learning rate.");
      post({ type: "progress", steps: rt.steps, loss });
      sendViews();
    } else {
      post({ type: "generation", generation: await rt.evolve(running.evolution) });
      sendViews(0);
    }
    await yieldNow();
    void loop(t);
  } catch (e) {
    running = null;
    post({ type: "stopped", error: e instanceof Error ? e.message : String(e) });
  }
}

self.onmessage = async (event: MessageEvent<ToWorker>) => {
  const m = event.data;
  const reply = (id: number, f: () => Promise<Omit<Extract<FromWorker, { type: "reply" }>, "type" | "id">> | Omit<Extract<FromWorker, { type: "reply" }>, "type" | "id">) =>
    Promise.resolve()
      .then(f)
      .then((r) => post({ type: "reply", id, ...r }))
      .catch((e) => post({ type: "reply", id, error: e instanceof Error ? e.message : String(e) }));

  if (m.type === "build") {
    token += 1;
    running = null;
    const modules = builtinModules();
    for (const c of m.flow.custom)
      modules[`custom:${c.id}`] = await loadComponent(c.code).catch(
        (e): ComponentModule => ({ label: "Your component", category: "custom", summary: "", inputs: [], outputs: [], props: {}, create: () => { throw new Error(`Its code has an error: ${e instanceof Error ? e.message : e}`); } }),
      );
    const next = new Runtime(m.flow, modules, m.sources, load, m.seed);
    const report = await next.build();
    if (m.weights) next.setWeights(m.weights);
    rt = next;
    build = m.build;
    post({ type: "built", build: m.build, report });
    sendViews(0);
  } else if (m.type === "inspect") {
    try {
      post({ type: "inspected", id: m.id, shape: shapeOf(await loadComponent(m.code)) });
    } catch (e) {
      post({ type: "inspected", id: m.id, error: e instanceof Error ? e.message : String(e) });
    }
  } else if (m.type === "train") {
    running = m;
    token += 1;
    loop(token);
  } else if (m.type === "pause") {
    running = null;
    token += 1;
    sendViews(0);
  } else if (m.type === "answer") {
    reply(m.id, () => ({ text: rt!.answer(m.question) }));
  } else if (m.type === "write") {
    reply(m.id, () => ({ text: rt!.write(m.prompt, m.length, m.temperature) }));
  } else if (m.type === "play") {
    reply(m.id, async () => rt!.play(Math.floor(Math.random() * 1e6), true));
  } else if (m.type === "weights") {
    reply(m.id, () => ({ weights: rt!.weights() }));
  } else if (m.type === "tick") {
    try {
      post({ type: "ticked", tick: rt ? rt.tick(m.pixels, m.time, m.evolve) : undefined });
      sendViews();
    } catch (e) {
      post({ type: "ticked", error: e instanceof Error ? e.message : String(e) });
    }
  }
};
