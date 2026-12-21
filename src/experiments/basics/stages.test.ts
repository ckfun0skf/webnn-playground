import { describe, expect, it } from "vitest";
import { STAGES } from "./stages";
import { error, initParams, newTrainer, plateaued, trainStep } from "./tinynet";

/** Train like the page does until solved or stuck; report where it ended. */
function run(id: string, maxSteps = 6000) {
  const s = STAGES.find((x) => x.id === id)!;
  const p = initParams(s.spec, s.seed ?? 1, s.init);
  const tr = newTrainer(p);
  const errors = [error(s.spec, p, s.data)];
  for (let i = 0; i < maxSteps; i += 1) {
    trainStep(s.spec, p, tr, s.data, s.lr);
    errors.push(error(s.spec, p, s.data));
    if (errors.at(-1)! < s.goal) return { solved: true, stuck: false, steps: i + 1, error: errors.at(-1)! };
    if (plateaued(errors)) return { solved: false, stuck: true, steps: i + 1, error: errors.at(-1)! };
  }
  return { solved: false, stuck: false, steps: maxSteps, error: errors.at(-1)! };
}

describe("from one neuron to a network", () => {
  for (const s of STAGES) {
    it(`${s.title} (${s.problem}) ${s.expect === "solve" ? "solves it" : "gets stuck"}`, () => {
      const r = run(s.id);
      if (s.expect === "solve") {
        expect(r.solved, `error ${r.error.toFixed(4)} after ${r.steps} steps`).toBe(true);
        expect(r.steps).toBeLessThan(3000);
      } else {
        expect(r.stuck, `error ${r.error.toFixed(4)} after ${r.steps} steps`).toBe(true);
        expect(r.error).toBeGreaterThan(s.goal * 2);
      }
    });
  }
});
