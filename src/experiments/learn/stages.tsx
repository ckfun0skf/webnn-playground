import type { ReactNode } from "react";
import { addNeuron, descentStep, error, fitNeuron, initParams, newTrainer, plateaued, sample, trainStep, type NetSpec, type Params, type Point } from "./tinynet";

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
  /**
   * How you work on it: drag the bars (the default), drag them with arrows showing the way
   * downhill, let the network step downhill itself, or build the network a neuron at a time.
   */
  mode?: "drag" | "arrows" | "step" | "build";
  /** For a network you build: the most neurons it can have. */
  maxNeurons?: number;
  /** Where none can fit: what you see once you get as close as it gets. */
  closest?: string;
  intro: ReactNode;
  /** Shown once it fits, or once the answer shows that nothing does. */
  outcome: ReactNode;
  /** The button to the next stage: the fix when stuck, the next problem when solved. */
  next: string;
}

/**
 * The answer the page can reveal, found the way the stage teaches.
 * - Bars to drag: train until nothing improves, for the neatest answer.
 * - Stepping downhill: plain gradient descent with bars, Adam without, until it fits.
 * - Building: add neurons one at a time, fitting each new one and then touching up the rest.
 */
export function findAnswer(stage: Stage, maxSteps = 6000): { p: Params; errors: number[]; fits: boolean } {
  const { spec, data, lr, goal } = stage;
  let p = initParams(spec, stage.seed ?? 1, stage.init);
  const errors = [error(spec, p, data)];
  const fits = () => errors[errors.length - 1] < goal;
  if (stage.mode === "build") {
    for (let n = spec.hidden; ; n += 1) {
      const grown = { ...spec, hidden: n };
      if (n > spec.hidden) p = addNeuron(p, 1, 0, 0);
      for (let round = 0; round < 3 && !fits(); round += 1)
        for (let i = n - 1; i >= 0 && !fits(); i -= 1) {
          p = fitNeuron(grown, p, data, i);
          errors.push(error(grown, p, data));
        }
      if (fits() || n >= (stage.maxNeurons ?? 8)) return { p, errors, fits: fits() };
    }
  }
  const tr = newTrainer(p);
  const stepping = stage.mode === "step";
  const byHand = knobs(stage).length > 0;
  for (let i = 0; i < maxSteps; i += 1) {
    if (stepping && byHand) descentStep(spec, p, data, lr);
    else trainStep(spec, p, tr, data, lr);
    const e = error(spec, p, data);
    errors.push(e);
    if (((stepping || !byHand) && e < goal) || !Number.isFinite(e) || plateaued(errors)) break;
  }
  return { p, errors, fits: fits() };
}

export type Knob = { key: "w" | "b" | "v"; i: number };

/**
 * The weights you can drag: each neuron's w and b, while there are few enough to set by hand.
 * In a network you build, the chosen neuron's w, b and v.
 */
export function knobs(stage: Stage, chosen = 0): Knob[] {
  const { hidden, bias } = stage.spec;
  if (stage.mode === "build") return (["w", "b", "v"] as const).map((key) => ({ key, i: chosen }));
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
    closest: "Parallel to the dots — but 1 below them, whatever w is.",
    outcome: (
      <>
        <b>w = 2</b> makes the line parallel to the dots, but it stays 1 below them. w only tilts the line around the center — <span className="math">w·0</span> is always 0 — so nothing here can lift it. The neuron needs a number of its own to add.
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
    closest: "As close as a straight line gets — it can’t bend into the V.",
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
    closest: "Two lines added up are still one straight line.",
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
    closest: "Two ramps can’t follow every turn of the wave.",
    outcome: (
      <>
        Two neurons give at most two bends. This wave needs more of them.
      </>
    ),
    next: "Add more neurons",
  },
  {
    id: "build",
    problem: "A wave",
    title: "Bend by bend",
    data: wave,
    spec: { ...relu(1), keepC: true },
    init: { w: [-1], b: [-1], v: [1] },
    mode: "build",
    maxNeurons: 8,
    lr: 0.05,
    speed: 1,
    goal: 0.06,
    expect: "solve",
    intro: (
      <>
        Build the network yourself, one neuron at a time. Each neuron adds a ramp with one bend: <b>b</b> moves the bend, <b>w</b> tilts the ramp and picks which way it faces, and <b>v</b> sets how much of it to add — below 0 flips it upside down. Add a neuron for every turn of the wave.
      </>
    ),
    outcome: (
      <>
        Each neuron put one bend where the wave needed it. With enough neurons a network can follow any curve — that’s why bigger networks can learn more.
      </>
    ),
    next: "Next problem: let it learn",
  },
  {
    id: "follow",
    problem: "y = 2x + 1",
    title: "Follow the arrows",
    data: shifted,
    spec: WITH_BIAS,
    init: { w: [-0.6], b: [-1] },
    mode: "arrows",
    lr: 0.1,
    speed: 1,
    goal: 0.06,
    expect: "solve",
    intro: (
      <>
        A network can’t see the dots the way you do. Instead it works out, for every weight, which way to nudge it to make the mistakes smaller. That’s the <b>arrow</b> on each bar: it points downhill, and it’s longer when that weight matters more. Follow the arrows.
      </>
    ),
    outcome: (
      <>
        Following the arrows is all training does. The arrows are the <b>gradient</b>, and working them out for every weight is called <b>backpropagation</b>.
      </>
    ),
    next: "Let the network follow them",
  },
  {
    id: "step",
    problem: "y = |x|",
    title: "One step at a time",
    data: vee,
    spec: pair("relu"),
    init: TWO_RAMPS,
    mode: "step",
    lr: 0.05,
    speed: 1,
    goal: 0.06,
    expect: "solve",
    intro: (
      <>
        Now the network follows the arrows itself. <b>One step</b> moves every bar a little in its arrow’s direction, all at once — longer arrows, bigger moves. Press it a few times, then let <b>Auto</b> keep going.
      </>
    ),
    outcome: (
      <>
        Many small steps downhill: that’s <b>gradient descent</b>. How far each step goes is the <b>learning rate</b>.
      </>
    ),
    next: "Try it on 25 weights",
  },
  {
    id: "wide",
    problem: "A wave",
    title: "25 arrows at once",
    data: wave,
    spec: relu(8),
    seed: 11,
    mode: "step",
    lr: 0.03,
    speed: 2,
    goal: 0.05,
    expect: "solve",
    intro: (
      <>
        Eight neurons start with random weights: 25 numbers, 25 arrows. Far too many to follow by hand, but the network follows them all at once. Press <b>Auto</b> and watch the ramps line up along the wave.
      </>
    ),
    outcome: (
      <>
        Nobody placed these bends — following the arrows did. Every network learns this way, from these 25 weights to the billions in a language model.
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
    mode: "step",
    lr: 0.05,
    speed: 1,
    goal: 0.02,
    expect: "solve",
    intro: (
      <>
        Now each dot is an answer: <b>1 = yes</b> in the middle, <b>0 = no</b> outside. The output goes through a <b>sigmoid</b>, <span className="math">σ(z) = 1 / (1 + e⁻ᶻ)</span>, which squashes any number into 0…1 — a probability. Press <b>Auto</b> to train it.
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
