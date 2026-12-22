/** @type {import("../sdk").ComponentModule} */
export default {
  label: "Embedding",
  category: "text",
  summary: "Gives every token, and every position, a list of numbers it learns.",
  inputs: [{ name: "tokens", type: "tokens", label: "Tokens" }],
  outputs: [{ name: "out", type: "vectors", label: "Vectors" }],
  props: {
    size: { kind: "number", label: "Numbers per token", default: 48, min: 8, max: 256, step: 8 },
    positions: { kind: "boolean", label: "Add positions", default: true, hint: "Without positions, the order of the tokens is lost." },
  },
  create({ props, inputs, nn }) {
    const { vocab, seq } = inputs.tokens;
    const D = props.size;
    const tokens = nn.use(new nn.layers.Embedding(vocab, D, nn.rng));
    const places = props.positions ? nn.use(new nn.layers.Embedding(seq, D, nn.rng)) : null;
    return {
      outputs: { out: { size: D, seq } },
      info: [`${vocab} tokens × ${D} numbers`],
      view() {
        const rows = Math.min(vocab, 24);
        return { kind: "heatmap", title: `The numbers of the first ${rows} tokens`, rows, cols: D, values: tokens.weight.data.subarray(0, rows * D) };
      },
      forward({ tokens: t }) {
        const [B, T] = t.shape;
        let x = tokens.lookup(t.ids, [B, T]);
        if (places) {
          const pos = new Int32Array(B * T);
          for (let b = 0; b < B; b += 1) for (let i = 0; i < T; i += 1) pos[b * T + i] = i;
          x = nn.add(x, places.lookup(pos, [B, T]));
        }
        return { out: x };
      },
    };
  },
};
