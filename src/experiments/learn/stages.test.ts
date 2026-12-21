import { describe, expect, it } from "vitest";
import { STAGES, findAnswer, knobs } from "./stages";
import { error, initParams } from "./tinynet";

const stage = (id: string) => STAGES.find((s) => s.id === id)!;

describe("from one neuron to a network", () => {
  for (const s of STAGES) {
    it(`${s.title} (${s.problem}) ${s.expect === "solve" ? "has an answer" : "has none"}`, () => {
      const r = findAnswer(s);
      const e = r.errors.at(-1)!;
      if (s.expect === "solve") {
        expect(r.fits, `error ${e.toFixed(4)} after ${r.errors.length} steps`).toBe(true);
        expect(r.errors.length).toBeLessThan(3000);
      } else {
        expect(r.fits, `error ${e.toFixed(4)}`).toBe(false);
        expect(e).toBeGreaterThan(s.goal * 2);
      }
    });
  }

  it("starts every stage away from its answer", () => {
    for (const s of STAGES) expect(error(s.spec, initParams(s.spec, s.seed ?? 1, s.init), s.data), s.id).toBeGreaterThan(s.goal);
  });

  it("lets you set the weights by hand while there are few of them", () => {
    expect(knobs(stage("neuron")).map((k) => k.key)).toEqual(["w"]);
    expect(knobs(stage("bias")).map((k) => k.key)).toEqual(["w", "b"]);
    expect(knobs(stage("relu"))).toHaveLength(4);
    expect(knobs(stage("wide"))).toHaveLength(0);
    expect(knobs(stage("build"), 2)).toEqual([
      { key: "w", i: 2 },
      { key: "b", i: 2 },
      { key: "v", i: 2 },
    ]);
  });

  it("builds the wave by hand with a few neurons, not all eight", () => {
    const r = findAnswer(stage("build"));
    expect(r.p.w.length).toBeLessThanOrEqual(6);
  });

  it("steps downhill to the V in a few dozen presses", () => {
    expect(findAnswer(stage("step")).errors.length).toBeLessThan(60);
  });

  it("fits y = 2x by hand on a round w", () => {
    const r = findAnswer(stage("neuron"));
    expect(Math.round(r.p.w[0] * 20) / 20).toBeCloseTo(2, 1);
  });
});
