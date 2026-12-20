import { Dna, GraduationCap, Mountain, Sparkles } from "lucide-react";
import { lessons, tracks } from "./lessons";

/*
 * The learning path: one track per way machines learn. Lesson steps live next to their
 * experiment (`experiments/<id>/lessons.tsx`) and load only when a lesson starts.
 */

tracks.register({
  id: "supervised",
  label: "Learning from examples",
  method: "Supervised learning",
  summary: "Show a network questions with their answers until it can answer new ones.",
  icon: GraduationCap,
  color: "#8b7bff",
});

tracks.register({
  id: "optimization",
  label: "How learning works",
  method: "Gradient descent",
  summary: "Training is a walk downhill on the error landscape. See how each step is chosen.",
  icon: Mountain,
  color: "#22d3ee",
});

tracks.register({
  id: "evolution",
  label: "Learning by trial and error",
  method: "Neuroevolution",
  summary: "No answers, only a score: keep the best networks, mutate, repeat.",
  icon: Dna,
  color: "#34d399",
});

tracks.register({
  id: "language",
  label: "Learning to write",
  method: "Language models",
  summary: "Predict the next token, again and again — the idea behind GPT.",
  icon: Sparkles,
  color: "#f472b6",
});

lessons.register({
  id: "first-model",
  label: "Your first model",
  track: "supervised",
  summary: "Teach a network to sort fruit from a table of examples.",
  minutes: 5,
  experiment: "builder",
  load: () => import("../experiments/model-builder/lessons").then((m) => m.firstModel),
});

lessons.register({
  id: "inside-network",
  label: "Inside a neural network",
  track: "supervised",
  summary: "See how layers of neurons carve up the plane.",
  minutes: 6,
  experiment: "lab",
  load: () => import("../experiments/neural-lab/lessons").then((m) => m.insideNetwork),
});

lessons.register({
  id: "overfitting",
  label: "Learning vs. memorizing",
  track: "supervised",
  summary: "Catch a network memorizing its examples, then fix it.",
  minutes: 5,
  experiment: "lab",
  load: () => import("../experiments/neural-lab/lessons").then((m) => m.overfitting),
});

lessons.register({
  id: "learning-rate",
  label: "The learning rate",
  track: "optimization",
  summary: "Too small crawls, too big explodes.",
  minutes: 4,
  experiment: "arena",
  load: () => import("../experiments/optimizer-arena/lessons").then((m) => m.learningRate),
});

lessons.register({
  id: "optimizers",
  label: "Momentum and Adam",
  track: "optimization",
  summary: "Race the optimizers through a curved valley.",
  minutes: 4,
  experiment: "arena",
  load: () => import("../experiments/optimizer-arena/lessons").then((m) => m.optimizersLesson),
});

lessons.register({
  id: "evolve-player",
  label: "Evolve a game player",
  track: "evolution",
  summary: "Breed networks that play Snake — then plug them into another world.",
  minutes: 6,
  experiment: "evolution",
  load: () => import("../experiments/evolution/lessons").then((m) => m.evolvePlayer),
});

lessons.register({
  id: "first-writer",
  label: "Your first language model",
  track: "language",
  summary: "Build a tokenizer, size a tiny GPT for your device, train it, and watch it write.",
  minutes: 7,
  experiment: "builder",
  load: () => import("../experiments/model-builder/gpt/lessons").then((m) => m.firstWriter),
});
