import { lazy } from "react";
import { Dna, Mountain, Network, Sparkles } from "lucide-react";
import { experiments } from "../app/experiments";
import { ArenaPreview, EvolutionPreview, LabPreview, TransformerPreview } from "./previews";

/*
 * Experiment plugins. Each entry is lazily loaded, appears in the nav, the home gallery
 * and the command palette. To add one: build a page component and register it here.
 */

experiments.register({
  id: "lab",
  label: "Neural Lab",
  shortLabel: "Lab",
  tagline: "Build an MLP, train it live, and watch every neuron carve up the plane.",
  icon: Network,
  accent: "#8b7bff",
  tags: ["MLP", "backprop", "gradients", "ablation"],
  component: lazy(() => import("./neural-lab/NeuralLab")),
  preview: LabPreview,
});

experiments.register({
  id: "arena",
  label: "Optimizer Arena",
  shortLabel: "Arena",
  tagline: "Race SGD, Momentum, Adam and friends across treacherous loss landscapes in 3D.",
  icon: Mountain,
  accent: "#22d3ee",
  tags: ["optimization", "loss landscape", "3D"],
  component: lazy(() => import("./optimizer-arena/Arena")),
  preview: ArenaPreview,
});

experiments.register({
  id: "transformer",
  label: "Transformer Lab",
  shortLabel: "GPT",
  tagline: "Train a tiny GPT in your browser and look inside its attention heads.",
  icon: Sparkles,
  accent: "#f472b6",
  tags: ["GPT", "attention", "embeddings", "Web Worker"],
  component: lazy(() => import("./transformer-lab/TransformerLab")),
  preview: TransformerPreview,
});

experiments.register({
  id: "evolution",
  label: "Neuroevolution",
  shortLabel: "Evolve",
  tagline: "Evolve a population of agents in your own JavaScript worlds — no gradients needed.",
  icon: Dna,
  accent: "#34d399",
  tags: ["genetic algorithm", "Web Workers", "WebNN", "custom environments"],
  component: lazy(() => import("./evolution/Evolution")),
  preview: EvolutionPreview,
});
