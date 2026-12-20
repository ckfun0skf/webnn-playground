import { describe, expect, it } from "vitest";
import { optimizers } from "../../core/optim";
import { defaultsOf } from "../../core/registry";
import { diagnose } from "./diagnose";
import { LabSession, type LabConfig } from "./engine";

const BASE: LabConfig = {
  dataset: "spiral",
  points: 400,
  noise: 0.35,
  trainRatio: 0.7,
  seed: 1,
  features: ["x", "y"],
  hidden: [8, 8, 6].map((units) => ({ units, activation: "tanh" })),
  init: "xavier",
  optimizer: "adam",
  hyper: { ...defaultsOf(optimizers.get("adam").hyper), lr: 0.03 },
  loss: "cross-entropy",
  batchSize: 16,
  l1: 0,
  l2: 0,
  dropout: 0,
};

function train(patch: Partial<LabConfig>, epochs: number): LabSession {
  const s = new LabSession({ ...structuredClone(BASE), ...patch });
  while (s.epoch < epochs) {
    s.trainStep();
    if (s.step % 20 === 0) s.record();
  }
  s.record();
  return s;
}

describe("diagnose", () => {
  it("stays quiet on a healthy run, even on its early plateau", () => {
    expect(diagnose(train({}, 40), 0.03)).toBeNull();
    expect(diagnose(train({}, 120), 0.03)).toBeNull();
  });

  it("blames a learning rate that flattened the neurons", () => {
    const d = diagnose(train({ hyper: { ...BASE.hyper, lr: 1 } }, 40), 0.03);
    expect(d).not.toBeNull();
    expect(d!.guessing).toBe(true);
    expect(d!.flatLayers.length).toBeGreaterThan(0);
    expect(d!.lrTooHigh).toBe(true);
    expect(d!.missing).toEqual([]);
  });

  it("names a switched-off position input", () => {
    const d = diagnose(train({ features: ["y", "sinx"], hyper: { ...BASE.hyper, lr: 1 } }, 40), 0.03);
    expect(d?.missing).toEqual(["x"]);
  });
});
