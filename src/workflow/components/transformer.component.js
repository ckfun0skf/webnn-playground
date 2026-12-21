/** @type {import("../sdk").ComponentModule} */
export default {
  label: "Transformer",
  category: "text",
  summary: "Lets every position look back at the ones before it (attention), then think it over.",
  inputs: [{ name: "in", type: "vectors", label: "Vectors" }],
  outputs: [{ name: "out", type: "vectors", label: "Vectors" }],
  props: {
    blocks: { kind: "number", label: "Blocks", default: 2, min: 1, max: 6, step: 1 },
    heads: {
      kind: "select",
      label: "Attention heads",
      default: "4",
      options: [
        { value: "1", label: "1" },
        { value: "2", label: "2" },
        { value: "4", label: "4" },
        { value: "8", label: "8" },
      ],
    },
    dropout: { kind: "number", label: "Dropout", default: 0, min: 0, max: 0.5, step: 0.05 },
  },
  create({ props, inputs, nn }) {
    const { size: D, seq } = inputs.in;
    const H = Number(props.heads);
    if (!seq) throw new Error("A transformer reads sequences: put it after an embedding.");
    if (D % H) throw new Error(`${D} numbers per token don't split into ${H} heads.`);
    const blocks = Array.from({ length: props.blocks }, () => nn.use(new nn.layers.TransformerBlock(D, H, nn.rng, props.dropout)));
    return {
      outputs: { out: { size: D, seq } },
      info: [`${props.blocks} block${props.blocks > 1 ? "s" : ""} · ${H} head${H > 1 ? "s" : ""}`],
      forward({ in: x }) {
        for (const block of blocks) x = block.forward(x);
        return { out: x };
      },
    };
  },
};
