import { describe, expect, it } from "vitest";
import "../core/optim";
import "../core/nn";
import { compileMLP } from "../core/engine/forward";
import { createSeededRandom } from "../playground/runtime/random";
import { normalizeGenerated, tableToText } from "../data/generator";
import { prepare } from "../data/table";
import { TabularTrainer } from "../experiments/model-builder/trainer";
import * as poleTeacher from "../data/generators/pole-teacher.generator.js";
import * as add from "../data/generators/add.generator.js";
import * as cartpole from "../playground/examples/cartpole.environment.js";
import type { PlaygroundEnvironmentContext, PlaygroundSessionResult } from "../playground/api/types";
import { foldEncoding, loadMlpIntoModule, moduleToMlp } from "./convert";

/* Tools connect through shared formats: code makes examples, examples train a network, the network plays an environment. */

async function balance(predict: (x: readonly number[]) => number[]): Promise<number> {
  let result: PlaygroundSessionResult | null = null;
  const rng = createSeededRandom(3);
  const ctx = {
    network: { predict: async (x: readonly number[]) => predict(x) },
    finish: async (r: PlaygroundSessionResult) => void (result = r),
    report: () => {},
    render: () => {},
    random: rng,
    step: async () => true,
    yield: async () => {},
    signal: new AbortController().signal,
    session: { sessionId: "t", generation: 0, candidateIndex: 0, seed: 3 },
    config: { maxSteps: 500, renderIntervalMs: 0 },
  } as unknown as PlaygroundEnvironmentContext;
  await cartpole.sessionStart(ctx);
  return (result as PlaygroundSessionResult | null)?.fitness ?? 0;
}

describe("connected tools", () => {
  it("turns generated objects into a table with the named answer column", () => {
    const g = normalizeGenerated(add.generate({ random: createSeededRandom(1), count: 20 }), add.outputs);
    expect(g.kind).toBe("table");
    if (g.kind !== "table") return;
    expect(g.table.columns.map((c) => c.role)).toEqual(["input", "input", "output"]);
    expect(g.table.rows).toHaveLength(20);
    const line = tableToText(g.table).split("\n")[0];
    const [a, b, sum] = g.table.rows[0];
    expect(line).toBe(`${a}, ${b} → ${sum}`);
  });

  it("explains unusable generator results", () => {
    expect(() => normalizeGenerated(42)).toThrow(/array of examples or a string/);
    expect(() => normalizeGenerated([])).toThrow(/no examples/);
    expect(normalizeGenerated("hello")).toEqual({ kind: "text", text: "hello" });
  });

  it("round-trips a trained network through the portable format", () => {
    const g = normalizeGenerated(add.generate({ random: createSeededRandom(2), count: 200 }), add.outputs);
    if (g.kind !== "table") throw new Error("expected a table");
    const data = prepare(g.table);
    const hidden = [{ units: 8, activation: "tanh" }];
    const a = new TabularTrainer(data, { hidden, optimizer: "adam", learningRate: 0.01, batchSize: 16, holdout: 0, seed: 1 });
    a.run(1e9, 30);
    const saved = moduleToMlp(a.model, hidden, "sum");
    const b = new TabularTrainer(data, { hidden, optimizer: "adam", learningRate: 0.01, batchSize: 16, holdout: 0, seed: 9 });
    loadMlpIntoModule(b.model, saved);
    expect(Array.from(b.outputs([0, 1, 2]))).toEqual(Array.from(a.outputs([0, 1, 2])));
    // Folded: takes plain numbers, answers in plain units.
    const raw = compileMLP(foldEncoding(saved, data));
    const row = g.table.rows[5].map(Number);
    const viaEncoder = a.predictRow(g.table.rows[5]);
    expect(viaEncoder?.kind).toBe("number");
    if (viaEncoder?.kind === "number") expect(raw([row[0], row[1]])[0]).toBeCloseTo(viaEncoder.values[0].value, 3);
  });

  it("a network taught by code-made examples balances the pole", async () => {
    const g = normalizeGenerated(poleTeacher.generate({ random: createSeededRandom(5), count: 800 }), poleTeacher.outputs);
    if (g.kind !== "table") throw new Error("expected a table");
    const data = prepare(g.table);
    const hidden = [{ units: 8, activation: "tanh" }];
    const t = new TabularTrainer(data, { hidden, optimizer: "adam", learningRate: 0.02, batchSize: 32, holdout: 0, seed: 1 });
    t.run(1e9, 60);
    const net = foldEncoding(moduleToMlp(t.model, hidden, "pole"), data);
    expect(net.inputSize).toBe(4);
    expect(net.layers.at(-1)!.units).toBe(2);
    const predict = compileMLP(net);
    const taught = await balance((x) => Array.from(predict(x)));
    const fixed = await balance(() => [1, 0]);
    expect(taught).toBeGreaterThan(fixed * 5);
  });
});
