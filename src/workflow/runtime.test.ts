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
});
