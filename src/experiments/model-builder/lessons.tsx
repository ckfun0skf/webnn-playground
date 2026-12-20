import type { LessonStep } from "../../learn/lessons";
import { STEPS, useBuilder } from "./store";
import { useWizard } from "./methods";

const at = (step: (typeof STEPS)[number]) => STEPS.indexOf(useBuilder.getState().step) >= STEPS.indexOf(step);
const lastTest = () => {
  const t = useBuilder.getState().trainer;
  const h = t?.history[t.history.length - 1];
  return t && h ? (t.test.length ? h.test : h.train) : null;
};

export const firstModel: LessonStep[] = [
  {
    title: "Learning from examples",
    body: (
      <>
        <p>
          The most common way to teach a neural network is <b>supervised learning</b>: you give it many questions <i>together with the right answers</i>, and it learns to answer new questions on its own.
        </p>
        <p>That is how spam filters, photo tagging and price estimates are made.</p>
      </>
    ),
    target: "builder-method-supervised",
    enter: () => {
      useWizard.getState().setMethod("supervised");
      useBuilder.getState().setStep("goal");
    },
  },
  {
    title: "Pick a problem",
    body: <p>You will teach a network to recognize fruit from a few measurements. The examples are ready-made.</p>,
    target: "builder-sample-fruit",
    task: "Open the Fruit sorter examples",
    done: () => useBuilder.getState().name === "Fruit sorter" && at("examples"),
  },
  {
    title: "Inputs and answers",
    body: (
      <>
        <p>
          Each row is one fruit. The <b>blue</b> columns are inputs — what the network gets to see. The <b>amber</b> column is the answer it must learn to give.
        </p>
        <p>You can edit any cell, add rows, or change what a column is used for.</p>
      </>
    ),
    target: "builder-grid",
  },
  {
    title: "Design the network",
    body: <p>The network turns the inputs into an answer through layers of neurons. Let’s look at it.</p>,
    target: "builder-next",
    task: "Go to the Network step",
    done: () => at("network"),
  },
  {
    title: "Train it",
    body: (
      <p>
        Training shows the examples to the network again and again. Each time, every connection is nudged a little so the answers get better. Watch the <b>error</b> curve fall.
      </p>
    ),
    target: "builder-train",
    task: "Go to Train and press the play button",
    done: () => (useBuilder.getState().trainer?.epoch ?? 0) >= 10,
  },
  {
    title: "Did it really learn?",
    body: (
      <>
        <p>
          Some examples were <b>held back</b>: the network never trained on them. Scoring well on those means it learned the pattern, not just memorized the examples.
        </p>
      </>
    ),
    target: "builder-verdict",
    task: "Reach 90% right on held-back examples",
    done: () => (lastTest()?.accuracy ?? 0) >= 0.9,
  },
  {
    title: "Use it",
    body: <p>Your network is ready. Ask it about a fruit it has never seen: try a 120 g yellow fruit, 3.5 cm wide.</p>,
    target: "builder-step-use",
    task: "Open the Use step",
    done: () => useBuilder.getState().step === "use",
  },
];
