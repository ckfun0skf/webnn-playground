/** @type {import("../sdk").ComponentModule} */
export default {
  label: "Neural network",
  category: "network",
  summary: "Layers of neurons: each one weighs what comes in, adds a bias, and bends it.",
  inputs: [{ name: "in", type: "vectors", label: "In" }],
  outputs: [{ name: "out", type: "vectors", label: "Out" }],
  props: {
    layers: { kind: "text", label: "Neurons per layer", default: "16, 16", hint: "One number per layer, separated by commas." },
    activation: {
      kind: "select",
      label: "Activation",
      default: "relu",
      options: [
        { value: "relu", label: "ReLU" },
        { value: "tanh", label: "Tanh" },
        { value: "sigmoid", label: "Sigmoid" },
        { value: "gelu", label: "GELU" },
      ],
    },
  },
  create({ props, inputs, wants, nn }) {
    const sizes = String(props.layers)
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean)
      .map(Number);
    if (sizes.some((n) => !Number.isInteger(n) || n < 1 || n > 512)) throw new Error("Neurons per layer: whole numbers from 1 to 512.");
    // A world downstream needs one output per move: a last layer of that size, without a bend.
    const last = wants.out?.size;
    const shape = last ? [...sizes, last] : sizes;
    let n = inputs.in.size;
    const layers = shape.map((units, i) => {
      const layer = { w: nn.param([n, units], props.activation === "relu" ? "he" : "xavier"), b: nn.param([units], "zeros"), bend: !(last && i === shape.length - 1) };
      n = units;
      return layer;
    });
    return {
      outputs: { out: { size: n, seq: inputs.in.seq } },
      info: [`${inputs.in.size} → ${shape.join(" → ")}`],
      forward({ in: x }) {
        for (const l of layers) {
          x = nn.add(nn.matmul(x, l.w), l.b);
          if (l.bend) x = nn.act(props.activation, x);
        }
        return { out: x };
      },
      // The picture: every neuron in columns, joined by its weights (orange above zero, blue
      // below), lit by what one example makes it output.
      view({ input }) {
        const seen = input("in");
        let acts;
        if (seen) {
          let x = nn.tensor(seen.slice(-inputs.in.size), [1, inputs.in.size]);
          acts = [Array.from(x.data)];
          for (const l of layers) {
            x = nn.add(nn.matmul(x, l.w), l.b);
            if (l.bend) x = nn.act(props.activation, x);
            acts.push(Array.from(x.data));
          }
        }
        return {
          kind: "network",
          title: seen ? "One example passing through" : "Its weights",
          layers: [inputs.in.size, ...shape],
          weights: layers.map((l) => l.w.data),
          activations: acts,
          labels: ["in", ...shape.map((_, i) => (i === shape.length - 1 ? "out" : `layer ${i + 1}`))],
        };
      },
    };
  },
};
