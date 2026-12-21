import { describe, expect, it } from "vitest";
import { STAGES, findAnswer, knobs } from "./stages";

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

  it("lets you set the weights by hand while there are few of them", () => {
    expect(knobs(STAGES.find((s) => s.id === "neuron")!).map((k) => k.key)).toEqual(["w"]);
    expect(knobs(STAGES.find((s) => s.id === "bias")!).map((k) => k.key)).toEqual(["w", "b"]);
    expect(knobs(STAGES.find((s) => s.id === "relu")!)).toHaveLength(4);
    expect(knobs(STAGES.find((s) => s.id === "wide")!)).toHaveLength(0);
  });

  it("fits y = 2x by hand on a round w", () => {
    const s = STAGES.find((x) => x.id === "neuron")!;
    const r = findAnswer(s);
    expect(Math.round(r.p.w[0] * 20) / 20).toBeCloseTo(2, 1);
  });
});
