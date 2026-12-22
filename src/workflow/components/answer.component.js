/** @type {import("../sdk").ComponentModule} */
export default {
  label: "Learn the answers",
  category: "goal",
  summary: "Compares the network's guess with the right answer: that error is what training shrinks.",
  inputs: [
    { name: "guess", type: "vectors", label: "Guess" },
    { name: "answers", type: "targets", label: "Answers" },
  ],
  outputs: [],
  props: {},
  create({ inputs, nn }) {
    const { kind, size, labels } = inputs.answers;
    if (kind === "tokens") throw new Error("These are next tokens: use “Predict the next token”.");
    // One last layer turns the guess into one number per class (or per answer column).
    const out = nn.use(new nn.layers.Linear(inputs.guess.size, size, { rng: nn.rng }));
    return {
      outputs: {},
      info: [kind === "classes" ? `picks 1 of ${size}: ${labels.join(", ")}` : `${size} number${size > 1 ? "s" : ""}`],
      loss({ guess, answers }) {
        const y = out.forward(guess);
        return kind === "classes" ? nn.crossEntropy(y, answers.classes) : nn.mseLoss(y, answers.numbers);
      },
      answer: ({ guess }) => out.forward(guess),
      // Classes: its odds for each, on one example; the right one is green.
      view({ inputs: got }) {
        if (kind !== "classes" || !got.guess) return null;
        const odds = Array.from(nn.softmax(out.forward(got.guess)).data.subarray(0, size));
        return { kind: "bars", title: "Its odds for one example (green: the right answer)", values: odds, labels, highlight: got.answers?.classes?.[0] };
      },
    };
  },
};
