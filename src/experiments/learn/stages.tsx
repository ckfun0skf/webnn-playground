import type { ReactNode } from "react";
import { error, initParams, newTrainer, plateaued, sample, trainStep, type NetSpec, type Params, type Point } from "./tinynet";

/**
 * The path from one neuron to a network. Each stage tries a network on a problem: either it
 * solves it, or it gets stuck and the stage explains why and offers the fix that the next
 * stage tries. To extend the path, add stages here.
 */
export interface Stage {
  id: string;
  /** The problem, shared by the stages that work on it. */
  problem: string;
  title: string;
  data: Point[];
  /** Yes/no answers (0 or 1) instead of numbers. */
  classify?: boolean;
  spec: NetSpec;
  /** Starting weights; random (seeded) when absent. */
  init?: Partial<Params>;
  seed?: number;
  lr: number;
  /** Training steps per animation frame, when the network finds the answer itself. */
  speed: number;
  /** The line fits once the error falls below this. */
  goal: number;
  /** Whether some weights fit the dots, or none can. */
  expect: "solve" | "stuck";
  intro: ReactNode;
  /** Shown once it fits, or once the answer shows that nothing does. */
  outcome: ReactNode;
  /** The button to the next stage: the fix when stuck, the next problem when solved. */
  next: string;
}

/**
 * What training finds from the stage's starting weights: the answer the page reveals. Where you
 * set the weights by hand it trains until nothing improves, for the neatest answer; otherwise it
 * stops once the network fits, as you would watch it.
 */
export function findAnswer(stage: Stage, maxSteps = 6000): { p: Params; errors: number[]; fits: boolean } {
  const { spec, data, lr, goal } = stage;
  const byHand = knobs(stage).length > 0;
  const p = initParams(spec, stage.seed ?? 1, stage.init);
  const tr = newTrainer(p);
  const errors = [error(spec, p, data)];
  for (let i = 0; i < maxSteps; i += 1) {
    trainStep(spec, p, tr, data, lr);
    const e = error(spec, p, data);
    errors.push(e);
    if ((!byHand && e < goal) || !Number.isFinite(e) || plateaued(errors)) break;
  }
  return { p, errors, fits: errors[errors.length - 1] < goal };
}

/** The weights you can drag: each neuron's w and b, while there are few enough to set by hand. */
export function knobs(stage: Stage): { key: "w" | "b"; i: number }[] {
  const { hidden, bias } = stage.spec;
  if (hidden > 2) return [];
  return Array.from({ length: Math.max(1, hidden) }, (_, i) => [{ key: "w" as const, i }, ...(bias ? [{ key: "b" as const, i }] : [])]).flat();
}

const NEURON: NetSpec = { hidden: 0, activation: "linear", bias: false, output: "linear" };
const WITH_BIAS: NetSpec = { ...NEURON, bias: true };
const relu = (hidden: number): NetSpec => ({ hidden, activation: "relu", bias: true, output: "linear" });
/** Two neurons whose answers are simply added up: few enough weights to set by hand. */
const pair = (activation: "linear" | "relu"): NetSpec => ({ hidden: 2, activation, bias: true, output: "linear", sumOut: true });

const line = sample((x) => 2 * x, { noise: 0.15, seed: 2 });
const shifted = sample((x) => 2 * x + 1, { noise: 0.15, seed: 3 });
const vee = sample((x) => Math.abs(x), { noise: 0.1, seed: 4 });
const wave = sample((x) => 1.5 * Math.sin(1.4 * x), { count: 41, noise: 0.08, seed: 5 });
const band = sample((x) => (Math.abs(x) < 1.2 ? 1 : 0), { count: 41, seed: 6 });

/** Two ramps that start out wrong but already face opposite ways. */
const TWO_RAMPS: Partial<Params> = { w: [0.6, -0.4], b: [0.6, -0.5] };

export const STAGES: Stage[] = [
  {
    id: "neuron",
    problem: "y = 2x",
    title: "One neuron",
    data: line,
    spec: NEURON,
    init: { w: [-0.6] },
    lr: 0.04,
    speed: 1,
    goal: 0.06,
    expect: "solve",
    intro: (
      <>
        A neuron multiplies its input by a <b>weight</b>: <span className="math">ŷ = w·x</span>. The red lines are its mistakes. Find the <b>w</b> that runs the line through the dots.
      </>
    ),
    outcome: (
      <>
        <b>w ≈ 2</b>. Training finds it the way you did: nudge the weight in the direction that makes the mistakes smaller, again and again.
      </>
    ),
    next: "Next problem: y = 2x + 1",
  },
  {
    id: "no-bias",
    problem: "y = 2x + 1",
    title: "Same neuron, new dots",
    data: shifted,
    spec: NEURON,
    init: { w: [-0.6] },
    lr: 0.04,
    speed: 1,
    goal: 0.06,
    expect: "stuck",
    intro: (
      <>
        These dots follow <span className="math">y = 2x + 1</span>. Can the same neuron fit them? Try <b>w</b>.
      </>
    ),
    outcome: (
      <>
        No w fits. <span className="math">w·0 = 0</span>, so every line this neuron draws goes through the center — and these dots pass 1 above it.
      </>
    ),
    next: "Add a bias",
  },
  {
    id: "bias",
    problem: "y = 2x + 1",
    title: "Add a bias",
    data: shifted,
    spec: WITH_BIAS,
    init: { w: [-0.6], b: [-1] },
    lr: 0.04,
    speed: 1,
    goal: 0.06,
    expect: "solve",
    intro: (
      <>
        Give the neuron a number of its own to add: <span className="math">ŷ = w·x + b</span>. The <b>weight</b> tilts the line, the <b>bias</b> slides it up and down.
      </>
    ),
    outcome: (
      <>
        <b>w ≈ 2, b ≈ 1</b>. Every neuron in a real network has a bias for exactly this reason.
      </>
    ),
    next: "Next problem: y = |x|",
  },
  {
    id: "straight",
    problem: "y = |x|",
    title: "Can a neuron bend?",
    data: vee,
    spec: WITH_BIAS,
    init: { w: [0.8], b: [-0.5] },
    lr: 0.05,
    speed: 2,
    goal: 0.06,
    expect: "stuck",
    intro: (
      <>
        These dots make a V. Can one neuron follow them?
      </>
    ),
    outcome: (
      <>
        <span className="math">w·x + b</span> is always a straight line — it can tilt and slide, never bend. The best it can do is a flat line through the middle.
      </>
    ),
    next: "Use two neurons",
  },
  {
    id: "two-linear",
    problem: "y = |x|",
    title: "Two neurons",
    data: vee,
    spec: pair("linear"),
    init: TWO_RAMPS,
    lr: 0.03,
    speed: 2,
    goal: 0.06,
    expect: "stuck",
    intro: (
      <>
        Two neurons look at x, each with its own w and b, and the answer adds them up: <span className="math">ŷ = (w₁x + b₁) + (w₂x + b₂)</span>. The dashed lines show each one’s share.
      </>
    ),
    outcome: (
      <>
        Still straight! Each share is a straight line, and <b>a line plus a line is a line</b>. Stacking more of these neurons can never make a bend.
      </>
    ),
    next: "Give each neuron a bend",
  },
  {
    id: "relu",
    problem: "y = |x|",
    title: "A bend: ReLU",
    data: vee,
    spec: pair("relu"),
    init: TWO_RAMPS,
    lr: 0.03,
    speed: 1,
    goal: 0.06,
    expect: "solve",
    intro: (
      <>
        Pass each neuron’s result through <b>ReLU</b>: keep it when it’s positive, otherwise 0. Now each share is a ramp with one bend. Make the two ramps into a V.
      </>
    ),
    outcome: (
      <>
        Two ramps facing opposite ways add up to a V. That bend — the <b>activation function</b> — is what lets a network learn curves at all.
      </>
    ),
    next: "Next problem: a wave",
  },
  {
    id: "two-bends",
    problem: "A wave",
    title: "Two bends for a wave?",
    data: wave,
    spec: pair("relu"),
    init: TWO_RAMPS,
    lr: 0.03,
    speed: 2,
    goal: 0.06,
    expect: "stuck",
    intro: (
      <>
        A wave bends up and down. Can two ramps follow it?
      </>
    ),
    outcome: (
      <>
        Two neurons give at most two bends. This wave needs more of them.
      </>
    ),
    next: "Add more neurons",
  },
  {
    id: "wide",
    problem: "A wave",
    title: "Eight neurons",
    data: wave,
    spec: relu(8),
    seed: 11,
    lr: 0.03,
    speed: 2,
    goal: 0.05,
    expect: "solve",
    intro: (
      <>
        Eight ReLU neurons, so up to eight bends — and the answer now weighs each share by its own <b>v</b>, which can turn a ramp upside down. That’s 25 numbers: too many to set by hand, so the network finds them itself.
      </>
    ),
    outcome: (
      <>
        Each neuron puts one bend where it’s needed. With enough neurons a network can follow any curve — that’s why bigger networks can learn more.
      </>
    ),
    next: "Next problem: yes or no",
  },
  {
    id: "yes-no",
    problem: "Yes or no",
    title: "Answers as probabilities",
    data: band,
    classify: true,
    spec: { ...relu(8), output: "sigmoid" },
    seed: 12,
    lr: 0.05,
    speed: 1,
    goal: 0.02,
    expect: "solve",
    intro: (
      <>
        Now each dot is an answer: <b>1 = yes</b> in the middle, <b>0 = no</b> outside. The output goes through a <b>sigmoid</b>, <span className="math">σ(z) = 1 / (1 + e⁻ᶻ)</span>, which squashes any number into 0…1 — a probability.
      </>
    ),
    outcome: (
      <>
        It says yes in the middle and no outside, and how sure it is. That’s a <b>classifier</b>, built from the same pieces as before.
      </>
    ),
    next: "What’s next",
  },
];
