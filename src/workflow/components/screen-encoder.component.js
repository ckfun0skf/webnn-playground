/** @type {import("../sdk").ComponentModule} */
export default {
  label: "Screen encoder",
  category: "world",
  summary: "Turns a screen into numbers a network can read: shrinks it by averaging blocks of pixels.",
  inputs: [{ name: "screen", type: "image", label: "Screen" }],
  outputs: [{ name: "out", type: "vectors", label: "Numbers" }],
  props: {
    block: { kind: "number", label: "Block size", default: 2, min: 1, max: 8, step: 1, hint: "Average each block × block of pixels into one number." },
  },
  create({ props, inputs, nn }) {
    const { width: W, height: H } = inputs.screen;
    const k = props.block;
    const w = Math.ceil(W / k);
    const h = Math.ceil(H / k);
    return {
      // No weights: there is nothing to learn, so nothing to train or mutate.
      learns: "none",
      outputs: { out: { size: w * h } },
      info: [`${W}×${H} → ${w}×${h} = ${w * h} numbers`],
      view({ output }) {
        const blocks = output("out");
        return blocks && { kind: "image", title: "What it hands on", width: w, height: h, values: blocks };
      },
      forward({ screen }) {
        const B = screen.shape[0];
        const out = new Float32Array(B * w * h);
        for (let b = 0; b < B; b += 1)
          for (let y = 0; y < H; y += 1)
            for (let x = 0; x < W; x += 1) out[b * w * h + Math.floor(y / k) * w + Math.floor(x / k)] += screen.data[b * W * H + y * W + x] / (k * k);
        return { out: nn.tensor(out, [B, w * h]) };
      },
    };
  },
};
