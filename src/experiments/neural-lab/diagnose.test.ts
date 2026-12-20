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

const ids = (s: LabSession) => diagnose(s, 0.03)?.causes.map((c) => c.id);

describe("diagnose", () => {
  it("stays quiet on a healthy run, even on its early plateau", () => {
    expect(diagnose(train({}, 40), 0.03)).toBeNull();
    expect(diagnose(train({}, 120), 0.03)).toBeNull();
  });

  it("names each setting that keeps the network flat whatever its starting weights", () => {
    expect(ids(train({ hyper: { ...BASE.hyper, lr: 1 } }, 40))).toEqual(["lr"]);
    expect(ids(train({ init: "zeros" }, 40))).toEqual(["init"]);
    expect(ids(train({ l2: 0.05 }, 40))).toEqual(["l2"]);
    expect(ids(train({ l1: 0.02 }, 40))).toEqual(["l1"]);
    expect(ids(train({ batchSize: 1 }, 40))).toEqual(["batch"]);
    expect(ids(train({ features: ["y", "sinx"], hyper: { ...BASE.hyper, lr: 1 } }, 40))).toEqual(["lr", "inputs"]);
  });

  it("gets every one of them learning again with its fix", () => {
    for (const patch of [{ hyper: { ...BASE.hyper, lr: 1 } }, { init: "zeros" }, { l2: 0.05 }, { l1: 0.02 }, { batchSize: 1 }]) {
      const stuck = diagnose(train(patch, 40), 0.03);
      expect(stuck).not.toBeNull();
      expect(diagnose(train({ ...patch, ...stuck!.patch }, 120), 0.03)).toBeNull();
    }
  });
});
