import { describe, expect, it } from "vitest";
import { EXAMPLE, FINALE, FINALE_GOAL, FINALE_RATE, NUDGE, ROUNDS, START, WEIGHTS, averageMiss, batchGrad, nudgeEffect, nudgeMiss, pass, roundStarts, slopeOf, steepest, update, weightName, afterOf, inputOf } from "./backprop";

describe("backprop lesson", () => {
  const ps = pass(START, EXAMPLE.x, EXAMPLE.y);

  it("starts with neuron 1 on, neuron 2 off, and ŷ short of y", () => {
    expect(ps.z[0]).toBeGreaterThan(0);
    expect(ps.z[1]).toBeLessThan(0);
    expect(ps.yhat).toBeCloseTo(1.5);
    expect(ps.error).toBeCloseTo(2.25);
    expect(ps.dy).toBeCloseTo(-3);
  });

  it("every slope is the slope of what it feeds times what comes in", () => {
    for (const r of WEIGHTS) expect(slopeOf(ps, r)).toBeCloseTo(afterOf(ps, r) * inputOf(ps, r));
  });

  it("a nudge moves the error by about slope × nudge", () => {
    for (const r of WEIGHTS) expect(nudgeEffect(START, r, EXAMPLE.x, EXAMPLE.y)).toBeCloseTo(slopeOf(ps, r) * NUDGE, 1);
  });

  it("the off neuron's weights have no say, and w₁ has the most", () => {
    for (const key of ["w", "b", "v"] as const) expect(nudgeEffect(START, { key, i: 1 }, EXAMPLE.x, EXAMPLE.y)).toBe(0);
    expect(weightName(steepest(ps.grad))).toBe("w₁");
  });

  it("each round has a different winner, and training lowers each example's error", () => {
    const starts = roundStarts();
    const winners = ROUNDS.map((r, k) => weightName(steepest(pass(starts[k], r.x, r.y).grad)));
    expect(winners).toEqual(["w₁", "v₂", "b₁"]);
    // Round 2: neuron 1 is off, so its weights have no slope.
    const r2 = pass(starts[1], ROUNDS[1].x, ROUNDS[1].y);
    expect(r2.z[0]).toBeLessThan(0);
    expect(r2.grad.w[0]).toBe(0);
    expect(r2.grad.w[1]).toBeGreaterThan(0);
    ROUNDS.forEach((r, k) => {
      const before = pass(starts[k], r.x, r.y);
      expect(pass(update(starts[k], before.grad), r.x, r.y).error).toBeLessThan(before.error);
    });
  });

  it("wiggling ranks the knobs the same way the slopes do", () => {
    const byWiggle = [...WEIGHTS].sort((a, b) => Math.abs(nudgeMiss(START, b, EXAMPLE.x, EXAMPLE.y)) - Math.abs(nudgeMiss(START, a, EXAMPLE.x, EXAMPLE.y))).map(weightName);
    const bySlope = [...WEIGHTS].sort((a, b) => Math.abs(slopeOf(ps, b)) - Math.abs(slopeOf(ps, a))).map(weightName);
    expect(byWiggle.slice(0, 4)).toEqual(bySlope.slice(0, 4));
  });

  it("learns the last step's examples by itself, in about a hundred steps", () => {
    let p = START;
    let steps = 0;
    while (averageMiss(p, FINALE) > FINALE_GOAL && steps < 400) {
      p = update(p, batchGrad(p, FINALE), FINALE_RATE);
      steps += 1;
    }
    expect(averageMiss(START, FINALE)).toBeGreaterThan(0.5);
    expect(steps).toBeLessThan(150);
  });
});
