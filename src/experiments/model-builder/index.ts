import { Dna, GraduationCap, Sparkles } from "lucide-react";
import { builderMethods } from "./methods";
import { SupervisedSources, useSupervisedFlow } from "./supervised";
import { useGptFlow } from "./gpt/flow";
import { TextSources } from "./gpt/TextStep";

/* The ways a network can learn, as wizard plug-ins. */

builderMethods.register({
  id: "supervised",
  label: "Learn from examples",
  method: "Supervised learning",
  icon: GraduationCap,
  body: "Show it questions together with the right answers. It learns to answer questions it has never seen.",
  uses: "Sorting things into kinds, predicting prices or scores",
  useFlow: useSupervisedFlow,
  sources: { title: "Where are your examples?", Component: SupervisedSources },
});

builderMethods.register({
  id: "language",
  label: "Learn to write",
  method: "Language model",
  icon: Sparkles,
  body: "It reads text and learns to predict the next token, until it can write in the same style on its own — a tiny GPT.",
  uses: "Text generation, how ChatGPT-like models work",
  useFlow: useGptFlow,
  sources: { title: "What should it read?", Component: TextSources },
});

builderMethods.register({
  id: "evolution",
  label: "Learn by trial and error",
  method: "Neuroevolution",
  icon: Dna,
  body: "No answers given. Many networks try a task; the best ones are copied with small changes, generation after generation.",
  uses: "Games, steering, control — any code that gives a score",
  route: "evolution",
});
