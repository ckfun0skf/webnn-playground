import { lazy } from "react";
import { BookOpen, Dna, Library, Mountain, Network, Sparkles, Wand2, Workflow } from "lucide-react";
import { experiments } from "../app/experiments";
import { ArenaPreview, BuilderPreview, LearnPreview, EvolutionPreview, LabPreview, LibraryPreview, TransformerPreview, WorkflowPreview } from "./previews";
// What each tool can do with saved assets (light: heavy modules load on use).
import "./model-builder/connections";
import "./evolution/connections";
import "./lab/connections";

/*
 * Experiment plugins. Each entry is lazily loaded, appears in the nav, the home gallery
 * and the command palette. To add one: build a page component and register it here.
 */

experiments.register({
  id: "learn",
  label: "Learn",
  shortLabel: "Learn",
  tagline: "Every subject in one place: grow one neuron into a network, then learn from examples, by evolution and to write.",
  icon: BookOpen,
  accent: "#a3e635",
  tags: ["lessons", "first steps", "hands-on", "guided"],
  component: lazy(() => import("./learn/Learn")),
  preview: LearnPreview,
});

experiments.register({
  id: "lab",
  label: "Lab",
  shortLabel: "Lab",
  tagline: "Build an AI from components — examples, tokenizer, transformer, neural network, a game world — wire them up and train it. Every component is code you can read, copy and write.",
  icon: Workflow,
  accent: "#8b7bff",
  tags: ["workflow", "components", "GPT", "neuroevolution", "your code"],
  component: lazy(() => import("./lab/Lab")),
  preview: WorkflowPreview,
});

experiments.register({
  id: "builder",
  label: "Model Builder",
  shortLabel: "Build",
  tagline: "Teach a network step by step — from examples, from code, or to write text like a tiny GPT. No AI background needed.",
  icon: Wand2,
  accent: "#fbbf24",
  tags: ["guided", "your data", "CSV", "supervised", "GPT"],
  component: lazy(() => import("./model-builder/ModelBuilder")),
  preview: BuilderPreview,
  lessonOnly: true,
});

experiments.register({
  id: "neural",
  label: "Neural Lab",
  shortLabel: "Neural",
  tagline: "Build an MLP, train it live, and watch every neuron carve up the plane.",
  icon: Network,
  accent: "#8b7bff",
  tags: ["MLP", "backprop", "gradients", "ablation"],
  component: lazy(() => import("./neural-lab/NeuralLab")),
  preview: LabPreview,
  lessonOnly: true,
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
  lessonOnly: true,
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
  lessonOnly: true,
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
  lessonOnly: true,
});

experiments.register({
  id: "library",
  label: "Library",
  shortLabel: "Library",
  tagline: "Everything you make — networks, examples, text and code — ready to plug into another tool.",
  icon: Library,
  accent: "#a78bfa",
  tags: ["save", "connect", "import", "export"],
  component: lazy(() => import("../library/Library")),
  preview: LibraryPreview,
});
