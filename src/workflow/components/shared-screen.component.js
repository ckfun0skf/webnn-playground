/** @type {import("../sdk").ComponentModule} */
export default {
  label: "Shared screen",
  category: "world",
  summary: "A window, tab or screen you share — a game, say — handed on frame by frame as pixels.",
  inputs: [],
  outputs: [{ name: "screen", type: "image", label: "Screen" }],
  props: {
    width: { kind: "number", label: "Pixels across", default: 24, min: 4, max: 64, step: 1, hint: "The shared screen is shrunk to this many pixels across…" },
    height: { kind: "number", label: "Pixels down", default: 24, min: 4, max: 64, step: 1, hint: "…and this many down, one brightness each." },
    fps: { kind: "number", label: "Frames a second", default: 10, min: 1, max: 30, step: 1 },
  },
  create({ props }) {
    const { width, height, fps } = props;
    return {
      // The Lab fills this output from the screen you share; the component itself computes nothing.
      feed: { port: "screen", width, height, fps },
      outputs: { screen: { width, height, size: width * height } },
      info: [`${width}×${height} pixels, ${fps} frames a second`],
      view({ output }) {
        const pixels = output("screen");
        return pixels && { kind: "image", title: "What it sees", width, height, values: pixels };
      },
    };
  },
};
