import { describe, expect, it } from "vitest";
import { createRng } from "../../core/tensor";
import type { PlaygroundEnvironmentContext, PlaygroundEnvironmentModule, PlaygroundSessionResult } from "../api/types";
import { PLAYGROUND_TEMPLATES } from "../templates";
import * as blank from "./blank.environment.js";
import * as snake from "./snake.environment.js";
import * as cartpole from "./cartpole.environment.js";
import * as seeker from "./seeker.environment.js";
import * as pixelCatch from "./pixel-catch.environment.js";

const modules: Record<string, PlaygroundEnvironmentModule> = { blank, snake, cartpole, seeker, "pixel-catch": pixelCatch } as never;

/** Runs one session with a fixed policy and returns the fitness the environment reports. */
async function runSession(id: string, policy: (input: readonly number[], outputs: number) => number[]): Promise<PlaygroundSessionResult & { renders: number }> {
  const template = PLAYGROUND_TEMPLATES.find((t) => t.id === id)!;
  const rng = createRng(1);
  let result: PlaygroundSessionResult | null = null;
  let renders = 0;
  const ctx: PlaygroundEnvironmentContext = {
    network: { predict: async (input) => {
      expect(input).toHaveLength(template.inputSize);
      return policy(input, template.outputSize);
    } },
    finish: async (r) => void (result = r),
    report: () => {},
    render: () => void (renders += 1),
    random: () => rng(),
    step: async () => true,
    yield: async () => {},
    signal: new AbortController().signal,
    session: { sessionId: "test", generation: 0, candidateIndex: 0, seed: 1 },
    config: { ...Object.fromEntries(template.parameters.map((p) => [p.key, p.default])), inputSize: template.inputSize, outputSize: template.outputSize },
  };
  await modules[id].sessionStart(ctx);
  expect(result).not.toBeNull();
  return { ...result!, renders };
}

describe("environment modules", () => {
  it.each(PLAYGROUND_TEMPLATES.map((t) => t.id))("%s reports a finite fitness and renders", async (id) => {
    const r = await runSession(id, (_input, n) => Array.from({ length: n }, (_, i) => (i === 0 ? 1 : 0)));
    expect(Number.isFinite(r.fitness)).toBe(true);
    expect(r.renders).toBeGreaterThan(0);
  });

  it("pole balancing rewards a sensible controller over a fixed push", async () => {
    const fixed = await runSession("cartpole", () => [1, 0]);
    // Push toward the side the pole leans to.
    const smart = await runSession("cartpole", (x) => (x[2] + 0.5 * x[3] > 0 ? [0, 1] : [1, 0]));
    expect(smart.fitness).toBeGreaterThan(fixed.fitness * 5);
  });

  it("pixel catch scores a player that follows the ball on the screen", async () => {
    // Read the ball's column from the top rows of pixels and move the paddle under it.
    const follow = (x: readonly number[]) => {
      const W = 9;
      const ball = x.slice(0, W * 9).findIndex((v) => v > 0) % W;
      const paddle = x.slice(W * 9).findIndex((v) => v > 0) + 1;
      return ball < paddle ? [1, 0, 0] : ball > paddle ? [0, 0, 1] : [0, 1, 0];
    };
    const still = await runSession("pixel-catch", () => [0, 1, 0]);
    const chase = await runSession("pixel-catch", follow);
    expect(chase.fitness).toBe(12);
    expect(chase.fitness).toBeGreaterThan(still.fitness);
  });

  it("target seeker rewards steering toward the target", async () => {
    const straight = await runSession("seeker", () => [0, 0]);
    const steer = await runSession("seeker", (x) => [x[0], -x[0]]);
    expect(steer.fitness).toBeGreaterThan(straight.fitness);
  });
});
