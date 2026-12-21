/** @type {import("../sdk").ComponentModule} */
export default {
  label: "Tokenizer",
  category: "text",
  summary: "Cuts the text into tokens, learned from the text itself, and asks: what comes next?",
  inputs: [{ name: "text", type: "text", label: "Text" }],
  outputs: [
    { name: "tokens", type: "tokens", label: "Tokens" },
    { name: "next", type: "targets", label: "Next tokens" },
  ],
  props: {
    method: {
      kind: "select",
      label: "Split into",
      default: "bpe",
      options: [
        { value: "char", label: "Characters" },
        { value: "bpe", label: "Subwords (BPE)" },
        { value: "word", label: "Words" },
      ],
    },
    vocab: { kind: "number", label: "Vocabulary size", default: 256, min: 32, max: 2048, step: 32, hint: "How many different tokens to learn (subwords and words)." },
    context: { kind: "number", label: "Context", default: 32, min: 4, max: 128, step: 4, hint: "How many tokens the network sees at once." },
  },
  create({ props, data, nn }) {
    const text = data.text;
    if (!text) throw new Error("Connect a text.");
    const tok = nn.text.build(props.method, text, props.vocab);
    const ids = tok.encode(text);
    const T = props.context;
    if (ids.length < T + 2) throw new Error(`The text is only ${ids.length} tokens: make the context shorter.`);
    const V = tok.vocab.length;
    return {
      outputs: { tokens: { vocab: V, seq: T }, next: { kind: "tokens", vocab: V, size: V } },
      info: [`${V} different tokens`, `${ids.length.toLocaleString()} tokens of text`],
      // Windows of T tokens from random places; each token's answer is the one after it.
      sample(batch, random) {
        const x = new Int32Array(batch * T);
        const y = new Int32Array(batch * T);
        for (let b = 0; b < batch; b += 1) {
          const start = Math.floor(random() * (ids.length - T - 1));
          x.set(ids.subarray(start, start + T), b * T);
          y.set(ids.subarray(start + 1, start + T + 1), b * T);
        }
        return { tokens: { ids: x, shape: [batch, T] }, next: { kind: "tokens", classes: y } };
      },
      encode: (prompt) => {
        const p = tok.encode(prompt);
        return { tokens: { ids: p, shape: [1, p.length] } };
      },
      decode: (out) => tok.decode(Array.from(out)),
    };
  },
};
