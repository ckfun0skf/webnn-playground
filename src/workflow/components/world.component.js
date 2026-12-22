/** @type {import("../sdk").ComponentModule} */
export default {
  label: "Game world",
  category: "world",
  summary: "Code that plays the network: it shows what it sees, follows its moves, and scores it.",
  inputs: [{ name: "moves", type: "vectors", label: "Moves", loop: true }],
  outputs: [
    { name: "sees", type: "vectors", label: "Sees" },
    { name: "screen", type: "image", label: "Screen" },
  ],
  props: {
    world: { kind: "source", source: "world", label: "World", default: "template:snake" },
  },
  // The network before it needs one output per move.
  wants: (_props, data) => (data.world ? { moves: { size: data.world.outputSize } } : {}),
  create({ data }) {
    const w = data.world;
    if (!w) throw new Error("Pick a world.");
    // A world with a screen shows only pixels; others hand over numbers it has measured.
    const screen = w.screen;
    return {
      outputs: screen ? { screen: { width: screen.width, height: screen.height, size: screen.width * screen.height } } : { sees: { size: w.inputSize, labels: w.inputLabels } },
      info: [w.name, screen ? `${screen.width}×${screen.height} screen → ${w.outputSize} moves` : `${w.inputSize} senses → ${w.outputSize} moves`],
      // The picture: the game itself, as its code draws it.
      view: ({ frame }) => frame && { kind: "game", title: "The game", frame },
      world: { source: w.source, inputSize: w.inputSize, outputSize: w.outputSize, config: w.config ?? {}, screen },
    };
  },
};
