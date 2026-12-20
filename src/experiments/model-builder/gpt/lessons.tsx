import type { LessonStep } from "../../../learn/lessons";
import { useWizard } from "../methods";
import { useBuilder } from "../store";
import { GPT_STEPS, modelKey, useGpt, type GptStepId } from "./store";

const at = (step: GptStepId) => useWizard.getState().method === "language" && GPT_STEPS.indexOf(useGpt.getState().step) >= GPT_STEPS.indexOf(step);
const trainedSteps = () => {
  const s = useGpt.getState();
  return s.builtWith === modelKey(s) ? s.progress.step : 0;
};

export const firstWriter: LessonStep[] = [
  {
    title: "A network that writes",
    body: (
      <>
        <p>
          ChatGPT-style models are <b>language models</b>. They are trained on one simple task: read some text, and predict what comes next.
        </p>
        <p>You will build a tiny one from scratch, right here in your browser.</p>
      </>
    ),
    target: "builder-method-language",
    task: "Choose “Learn to write”",
    enter: () => {
      // Show the shared Goal step whichever method is open.
      useGpt.getState().setStep("goal");
      useBuilder.getState().setStep("goal");
    },
    done: () => useWizard.getState().method === "language",
  },
  {
    title: "Give it something to read",
    body: <p>Everything it learns comes from the text you give it. Nursery rhymes are short and full of patterns — a good start.</p>,
    target: "gpt-corpus-rhymes",
    task: "Pick Nursery rhymes",
    done: () => useGpt.getState().textName === "Nursery rhymes" && at("text"),
  },
  {
    title: "Cut text into tokens",
    body: (
      <p>
        Networks only work with numbers, so text is cut into <b>tokens</b> — letters, word pieces or words — and each one gets a number.
      </p>
    ),
    target: "builder-next",
    task: "Go to the Tokens step",
    done: () => at("tokenizer"),
  },
  {
    title: "Subwords, like GPT",
    body: (
      <>
        <p>
          <b>Subwords</b> start from single letters and keep gluing together the pairs that appear most often. Common words end up as one token; rare words are built from pieces.
        </p>
        <p>Look at how the rhymes get split — each color is one token.</p>
      </>
    ),
    target: "gpt-tokenizer-kind",
  },
  {
    title: "How big a brain?",
    body: (
      <>
        <p>
          Each token becomes a list of numbers — its <b>embedding</b>. Bigger embeddings and more layers can learn more, but take longer to train.
        </p>
        <p>The sizes here are timed on your own device, so the best fit actually runs well on it.</p>
      </>
    ),
    target: "builder-next",
    task: "Go to the Model step",
    done: () => at("model"),
  },
  {
    title: "Train it",
    body: (
      <p>
        At every position in the text, the network guesses the next token, sees the real one, and adjusts. Watch the samples: noise first, then letters, then words.
      </p>
    ),
    target: "builder-next",
    task: "Go to Train and press play for 300 steps",
    done: () => trainedSteps() >= 300,
  },
  {
    title: "Guessing gets sharper",
    body: (
      <p>
        At first it chooses blindly among every token. As it learns, it hesitates between fewer and fewer — that number is shown here, and it keeps dropping.
      </p>
    ),
    target: "gpt-verdict",
  },
  {
    title: "Let it write",
    body: <p>Now give it a start and let it continue, one token at a time.</p>,
    target: "builder-step-run",
    task: "Open the Run step and write one token",
    done: () => useGpt.getState().run.traces.length > 0,
  },
  {
    title: "Look inside",
    body: (
      <>
        <p>
          This is the network in action for the token it just wrote. <b>Attention heads</b> look back at earlier tokens for clues; <b>neurons</b> combine what they found; the last stage turns it all into a probability for every token.
        </p>
        <p>Tap any token it writes to see how it was chosen.</p>
      </>
    ),
    target: "gpt-inspector",
  },
];
