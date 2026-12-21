/** @type {import("../sdk").ComponentModule} */
export default {
  label: "Predict the next token",
  category: "goal",
  summary: "At every position, guesses the token that comes next. Writing is guessing, one token at a time.",
  inputs: [
    { name: "guess", type: "vectors", label: "Vectors" },
    { name: "next", type: "targets", label: "Next tokens" },
  ],
  outputs: [],
  props: {},
  create({ inputs, nn }) {
    if (inputs.next.kind !== "tokens") throw new Error("Connect the tokenizer's next tokens.");
    const V = inputs.next.vocab;
    const norm = nn.use(new nn.layers.LayerNorm(inputs.guess.size));
    const out = nn.use(new nn.layers.Linear(inputs.guess.size, V, { rng: nn.rng }));
    const logits = (x) => out.forward(norm.forward(x));
    return {
      outputs: {},
      info: [`odds for each of ${V} tokens`],
      loss: ({ guess, next }) => nn.crossEntropy(logits(guess), next.classes),
      answer: ({ guess }) => logits(guess),
    };
  },
};
