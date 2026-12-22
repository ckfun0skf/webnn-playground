import { describe, expect, it } from "vitest";
import * as snake from "../playground/examples/snake.environment.js";
import * as pixelCatch from "../playground/examples/pixel-catch.environment.js";
import { PLAYGROUND_TEMPLATES } from "../playground/templates";
import { builtinModules } from "./builtins";
import { connect, order, wireProblem, type Workflow } from "./graph";
import { Runtime, type Loader } from "./runtime";
import { resolveSources } from "./sources";
import { TEMPLATES } from "./templates";

const modules = builtinModules();
const lookup = (t: string) => modules[t];
const source = (id: string) => PLAYGROUND_TEMPLATES.find((t) => t.id === id)!.source;
// Worlds load from their source; in tests, map each source to its module.
const load: Loader = async (code) => (code === source("snake") ? snake : code === source("pixel-catch") ? pixelCatch : {}) as Record<string, unknown>;

async function runtimeFor(id: string, edit?: (f: Workflow) => Workflow) {
  let flow = structuredClone(TEMPLATES.find((t) => t.id === id)!.flow);
  if (edit) flow = edit(flow);
  const sources = await resolveSources(flow, modules, async () => undefined);
  const rt = new Runtime(flow, modules, sources, load, 3);
  return { rt, report: await rt.build(), flow };
}

describe("workflow graph", () => {
  it("only joins ports of the same type, and never into a loop", () => {
    const flow = TEMPLATES.find((t) => t.id === "numbers")!.flow;
    expect(wireProblem(flow, lookup, { node: "data", port: "answers" }, { node: "net", port: "in" })).toMatch(/can't go into/);
    expect(wireProblem(flow, lookup, { node: "net", port: "out" }, { node: "net", port: "in" })).toMatch(/itself/);
    expect(wireProblem(flow, lookup, { node: "data", port: "questions" }, { node: "net", port: "in" })).toBeNull();
    // The world's loop input is read last, so a network feeding it is not a cycle.
    const snakeFlow = TEMPLATES.find((t) => t.id === "snake")!.flow;
    expect(order(snakeFlow, lookup).map((n) => n.id)).toEqual(["world", "net"]);
    const replaced = connect(snakeFlow, { node: "net", port: "out" }, { node: "world", port: "moves" }, "w9");
    expect(replaced.wires.filter((w) => w.to.port === "moves")).toHaveLength(1);
  });
});

describe("workflow runtime", () => {
  it("learns a table of examples by gradient descent, then answers", async () => {
    const { rt, report } = await runtimeFor("numbers");
    expect(Object.values(report.nodes).every((n) => !n.error)).toBe(true);
    expect(report.methods).toEqual(["gradient"]);
    expect(report.ask).toBe("study hours, sleep hours");
    const first = rt.trainStep(32, 0.01);
    let last = first;
    for (let i = 0; i < 300; i += 1) last = rt.trainStep(32, 0.01);
    expect(last).toBeLessThan(first * 0.7);
    expect(rt.answer("9, 8")).toMatch(/^(pass|fail) \(\d+% sure\)$/);
    expect(() => rt.answer("9")).toThrow(/separated by commas/);
  });

  it("builds a tiny GPT that learns and writes", async () => {
    const { rt, report } = await runtimeFor("gpt", (f) => ({
      ...f,
      nodes: f.nodes.map((n) => (n.id === "tf" ? { ...n, props: { blocks: 1, heads: "2" } } : n.id === "emb" ? { ...n, props: { size: 16 } } : n.id === "tok" ? { ...n, props: { method: "char", context: 16 } } : n)),
    }));
    expect(report.nodes.tf.error).toBeUndefined();
    expect(report.methods).toEqual(["gradient"]);
    expect(report.writes).toBe(true);
    const first = rt.trainStep(8, 0.01);
    let last = first;
    for (let i = 0; i < 40; i += 1) last = rt.trainStep(8, 0.01);
    expect(last).toBeLessThan(first);
    expect(rt.write("Twinkle", 12)).toHaveLength(12);
  });

  it("says what's missing instead of building half a workflow", async () => {
    const { report } = await runtimeFor("numbers", (f) => ({ ...f, wires: f.wires.filter((w) => w.id !== "w3") }));
    expect(report.nodes.goal.error).toMatch(/Connect its answers/);
    expect(report.methods).toEqual([]);
  });

  it("evolves a network that plays Snake", async () => {
    const { rt, report } = await runtimeFor("snake");
    expect(report.methods).toEqual(["evolution"]);
    expect(report.nodes.net.info[0]).toBe("11 → 12 → 3");
    const g1 = await rt.evolve({ population: 8, rate: 0.1, strength: 0.3, elites: 2 });
    const g2 = await rt.evolve({ population: 8, rate: 0.1, strength: 0.3, elites: 2 });
    expect(g2.generation).toBe(2);
    expect(g2.bestEver).toBeGreaterThanOrEqual(g1.best);
    expect(g2.frames!.length).toBeGreaterThan(0);
  });

  it("plays a game to watch, by the world's own settings, and stops when told to", async () => {
    const { rt, report } = await runtimeFor("snake");
    expect(report.plays!.settings.map((x) => x.key)).toEqual(["maxStepWithoutApple"]);
    let seen = 0;
    await rt.play(5, { world: { maxStepWithoutApple: 5 }, onFrame: () => (seen += 1) > 0 });
    expect(seen).toBeGreaterThan(1);
    // The world's card shows the game, and the network the senses of that very moment.
    const pic = rt.views().world;
    expect("views" in pic && pic.views[0].kind).toBe("game");
    seen = 0;
    await rt.play(5, { onFrame: () => (seen += 1) < 2 });
    expect(seen).toBe(2);
  });

  it("scores players over several games, and hands its champion to another copy of the workflow", async () => {
    const { rt } = await runtimeFor("snake");
    const settings = { population: 6, rate: 0.2, strength: 0.5, elites: 2, games: 2 };
    for (let i = 0; i < 5; i += 1) await rt.evolve(settings, false);
    const { rt: workflow } = await runtimeFor("snake");
    expect(workflow.setWeights(rt.weights())).toBe(1);
    expect(await workflow.play(9)).toEqual(await rt.play(9));
  });

  it("plays from pixels only, through a screen encoder that never learns", async () => {
    const { rt, report } = await runtimeFor("pixels");
    expect(report.nodes.enc.learns).toBe("none");
    expect(report.nodes.enc.info[0]).toBe("9×10 → 9×10 = 90 numbers");
    expect(report.methods).toEqual(["evolution"]);
    const g = await rt.evolve({ population: 6, rate: 0.1, strength: 0.3, elites: 1 });
    expect(Number.isFinite(g.best)).toBe(true);
  });

  it("tells a world that its network has the wrong number of moves", async () => {
    // A network fed into a world sizes its last layer to the world's moves on its own…
    const { report } = await runtimeFor("snake");
    expect(report.nodes.world.error).toBeUndefined();
    // …so a mismatch only comes from a component that can't, like a fixed encoder.
    const { report: bad } = await runtimeFor("pixels", (f) => ({ ...f, nodes: f.nodes.filter((n) => n.id !== "net"), wires: [f.wires[0], { id: "w9", from: { node: "enc", port: "out" }, to: { node: "world", port: "moves" } }] }));
    expect(bad.nodes.world.error).toMatch(/3 moves, but gets 90/);
  });

  it("learns live from a shared screen: the referee starts and ends each game and scores it", async () => {
    const { rt, report } = await runtimeFor("live");
    expect(report.live).toEqual({ width: 24, height: 24, fps: 10, scored: true, keys: ["ArrowLeft", "-", "ArrowRight"] });
    expect(report.methods).toEqual(["evolution"]);
    // A pretend game: the screen changes while a game is on, then freezes at game over.
    // Game k lasts k + 1 seconds, so the referee should score it about k + 1.
    const settings = { population: 4, rate: 0.1, strength: 0.3, elites: 1 };
    const random = () => Math.random();
    let t = 0;
    const ended: number[] = [];
    let generation;
    let frozen = new Float32Array(24 * 24);
    for (let game = 0; game < 4; game += 1) {
      for (let f = 0; f < (game + 1) * 10; f += 1, t += 0.1) {
        frozen = Float32Array.from({ length: 24 * 24 }, random);
        const tick = rt.tick(frozen, t, settings);
        expect(tick.key).toMatch(/^(ArrowLeft|-|ArrowRight)$/);
        expect(tick.moves).toHaveLength(3);
        if (f > 0) expect(tick.playing).toBe(true);
      }
      for (let f = 0; f < 10; f += 1, t += 0.1) {
        const tick = rt.tick(frozen, t, settings);
        if (tick.ended !== undefined) ended.push(tick.ended);
        generation ??= tick.generation;
      }
    }
    expect(ended.map(Math.round)).toEqual([1, 2, 3, 4]);
    expect(generation).toMatchObject({ generation: 1 });
    expect(generation!.best).toBeCloseTo(ended[3], 5);
  });

  it("shows each component: the network lights up for one example, and its picture follows training", async () => {
    const { rt, flow } = await runtimeFor("numbers");
    const views = rt.views();
    const net = flow.nodes.find((n) => n.type === "network")!.id;
    const goal = flow.nodes.find((n) => n.type === "answer")!.id;
    const pic = views[net];
    expect("views" in pic && pic.views[0].kind).toBe("network");
    const before = "views" in pic && pic.views[0].kind === "network" ? pic.views[0] : null;
    expect(before!.activations).toHaveLength(before!.layers.length);
    expect(before!.weights[0]).toHaveLength(before!.layers[0] * before!.layers[1]);
    const odds = views[goal];
    expect("views" in odds && odds.views[0].kind).toBe("bars");
    const w0 = Array.from(before!.weights[0]);
    for (let i = 0; i < 20; i += 1) rt.trainStep(16, 0.01);
    const after = rt.views()[net];
    expect("views" in after && after.views[0].kind === "network" && Array.from(after.views[0].weights[0])).not.toEqual(w0);
  });

  it("reports a view that fails, without breaking the workflow", async () => {
    const broken = { ...modules.network, create: async (ctx: Parameters<(typeof modules.network)["create"]>[0]) => ({ ...(await modules.network.create(ctx)), view: () => { throw new Error("no picture"); } }) };
    const flow = structuredClone(TEMPLATES.find((t) => t.id === "numbers")!.flow);
    const sources = await resolveSources(flow, modules, async () => undefined);
    const rt = new Runtime(flow, { ...modules, network: broken }, sources, load, 3);
    const report = await rt.build();
    expect(report.methods).toEqual(["gradient"]);
    const net = flow.nodes.find((n) => n.type === "network")!.id;
    expect(rt.views()[net]).toEqual({ error: "no picture" });
  });

  it("saves its weights and puts them back after a rebuild", async () => {
    const a = await runtimeFor("numbers");
    for (let i = 0; i < 50; i += 1) a.rt.trainStep(32, 0.01);
    const saved = a.rt.weights();
    const question = "6, 7";
    const b = await runtimeFor("numbers");
    expect(b.rt.setWeights(saved)).toBe(2);
    expect(b.rt.answer(question)).toBe(a.rt.answer(question));
    expect(b.rt.weights()).toEqual(saved);
  });
});
