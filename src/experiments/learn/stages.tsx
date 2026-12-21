import type { ReactNode } from "react";
import { sample, type NetSpec, type Params, type Point } from "./tinynet";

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
  /** Training steps per animation frame. */
  speed: number;
  /** Weights you can drag yourself. */
  sliders?: ("w" | "b")[];
  /** Solved once the error falls below this. */
  goal: number;
  /** What happens: this network solves the problem, or gets stuck on it. */
  expect: "solve" | "stuck";
  intro: ReactNode;
  /** Shown once it is solved, or once it is clearly stuck. */
  outcome: ReactNode;
  /** The button to the next stage: the fix when stuck, the next problem when solved. */
  next: string;
}

const NEURON: NetSpec = { hidden: 0, activation: "linear", bias: false, output: "linear" };
const WITH_BIAS: NetSpec = { ...NEURON, bias: true };
const relu = (hidden: number): NetSpec => ({ hidden, activation: "relu", bias: true, output: "linear" });

const line = sample((x) => 2 * x, { noise: 0.15, seed: 2 });
const shifted = sample((x) => 2 * x + 1, { noise: 0.15, seed: 3 });
const vee = sample((x) => Math.abs(x), { noise: 0.1, seed: 4 });
const wave = sample((x) => 1.5 * Math.sin(1.4 * x), { count: 41, noise: 0.08, seed: 5 });
const band = sample((x) => (Math.abs(x) < 1.2 ? 1 : 0), { count: 41, seed: 6 });

/** Two ramps that start out wrong but already face opposite ways. */
const TWO_RAMPS: Partial<Params> = { w: [0.6, -0.4], b: [0.6, -0.5], v: [0.5, 0.4], c: 0.4 };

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
    sliders: ["w"],
    goal: 0.02,
    expect: "solve",
    intro: (
      <>
        A neuron multiplies its input by a <b>weight</b>: <span className="math">ŷ = w·x</span>. The red lines are its mistakes. Drag <b>w</b> until the line runs through the dots — or press <b>Learn</b> and watch it find w by itself.
      </>
    ),
    outcome: (
      <>
        It found <b>w ≈ 2</b>. That’s all learning is: nudge each weight a little in the direction that makes the mistakes smaller, again and again.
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
    sliders: ["w"],
    goal: 0.05,
    expect: "stuck",
    intro: (
      <>
        These dots follow <span className="math">y = 2x + 1</span>. Can the same neuron fit them? Drag <b>w</b>, then press <b>Learn</b>.
      </>
    ),
    outcome: (
      <>
        It’s stuck. Whatever w is, <span className="math">w·0 = 0</span>: every line this neuron can draw goes through the center. These dots pass 1 above it.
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
    sliders: ["w", "b"],
    goal: 0.02,
    expect: "solve",
    intro: (
      <>
        Give the neuron a number of its own to add: <span className="math">ŷ = w·x + b</span>. This <b>bias</b> slides the line up and down.
      </>
    ),
    outcome: (
      <>
        Solved: <b>w ≈ 2, b ≈ 1</b>. Every neuron in a real network has a bias for exactly this reason.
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
    sliders: ["w", "b"],
    goal: 0.03,
    expect: "stuck",
    intro: (
      <>
        These dots make a V. Press <b>Learn</b> and see what one neuron does.
      </>
    ),
    outcome: (
      <>
        Stuck again. <span className="math">w·x + b</span> is always a straight line — it can tilt and slide, never bend. The best it can do is a flat line through the middle.
      </>
    ),
    next: "Use two neurons",
  },
  {
    id: "two-linear",
    problem: "y = |x|",
    title: "Two neurons",
    data: vee,
    spec: { hidden: 2, activation: "linear", bias: true, output: "linear" },
    init: TWO_RAMPS,
    lr: 0.03,
    speed: 2,
    goal: 0.03,
    expect: "stuck",
    intro: (
      <>
        Two neurons look at x, each with its own w and b, and an output neuron adds up what they say. The dashed lines show each one’s share.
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
    spec: relu(2),
    init: TWO_RAMPS,
    lr: 0.03,
    speed: 1,
    goal: 0.03,
    expect: "solve",
    intro: (
      <>
        Pass each neuron’s result through <b>ReLU</b>: keep it when it’s positive, otherwise 0. Now each neuron is a ramp with one bend.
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
    spec: relu(2),
    init: TWO_RAMPS,
    lr: 0.03,
    speed: 2,
    goal: 0.05,
    expect: "stuck",
    intro: (
      <>
        A wave bends up and down. Can two ramps follow it? Press <b>Learn</b>.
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
        Eight ReLU neurons, so up to eight bends. Watch the dashed ramps line up along the wave.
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
