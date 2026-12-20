import { Cpu, FileText, Play, Puzzle, Sparkles } from "lucide-react";
import type { Flow, FlowStep } from "../methods";
import { GPT_STEPS, modelKey, useGpt, type GptStepId } from "./store";
import { TextStep, textIssue } from "./TextStep";
import { TokenizerStep } from "./TokenizerStep";
import { ModelStep } from "./ModelStep";
import { GptTrainStep } from "./GptTrainStep";
import { RunStep } from "./RunStep";

import "./gpt.css";

/* Language modeling: text → tokens → a small GPT that predicts the next token. */

const STEPS: FlowStep[] = [
  {
    id: "text",
    label: "Text",
    icon: FileText,
    title: "Give it something to read",
    next: "Build the tokenizer",
    guide: (
      <>
        <p>A language model learns only from the text you give it. Everything it will ever write is an echo of the patterns in here.</p>
        <p>A few thousand characters is enough to learn spelling and words; more text teaches more.</p>
      </>
    ),
    render: () => <TextStep />,
  },
  {
    id: "tokenizer",
    label: "Tokens",
    icon: Puzzle,
    title: "Build a tokenizer",
    next: "Size the model",
    guide: (
      <>
        <p>
          Networks work with numbers, so text is cut into <b>tokens</b> — pieces from a fixed vocabulary — and each piece gets a number.
        </p>
        <p>
          The tokenizer is learned from your text. GPT models use <b>subwords</b>: common words become one token, rare ones are built from pieces.
        </p>
      </>
    ),
    render: () => <TokenizerStep />,
  },
  {
    id: "model",
    label: "Model",
    icon: Cpu,
    title: "Size the model",
    next: "Train it",
    guide: (
      <>
        <p>
          Every token becomes a list of numbers, its <b>embedding</b>. Then layers of <b>attention</b> (look back at earlier tokens) and <b>neurons</b> (think about what they found) refine it.
        </p>
        <p>Bigger models can learn more, but train slower. The best fit is measured on this device.</p>
      </>
    ),
    render: () => <ModelStep />,
  },
  {
    id: "train",
    label: "Train",
    icon: Play,
    title: "Train it",
    next: "Run it",
    guide: (
      <>
        <p>
          Training is supervised learning in disguise: at every position in the text, the <b>next token is the answer</b>. The network guesses, sees the real next token, and adjusts.
        </p>
        <p>Ten percent of the text is held back to check it isn’t just memorizing.</p>
      </>
    ),
    render: () => <GptTrainStep />,
  },
  {
    id: "run",
    label: "Run",
    icon: Sparkles,
    title: "Let it write",
    guide: (
      <>
        <p>Give it a start. It predicts a probability for every token, picks one, adds it to the text, and repeats.</p>
        <p>Tap any token it wrote to follow that one decision through every layer of the network.</p>
      </>
    ),
    render: () => <RunStep />,
  },
];

export function useGptFlow(): Flow {
  const s = useGpt();
  const valid = !textIssue(s.text);
  const trained = s.builtWith === modelKey(s) && s.progress.step > 0;
  const open: Record<string, boolean> = { text: s.textName !== "" || !!s.text, tokenizer: valid, model: valid, train: valid, run: trained };
  const index = GPT_STEPS.indexOf(s.step);
  const next = GPT_STEPS[index + 1];
  const blocker = next && !open[next] ? (s.step === "train" ? "Train for a moment first." : textIssue(s.text)) : null;
  return { steps: STEPS, step: s.step, setStep: (id) => s.setStep(id as GptStepId), open, blocker };
}
