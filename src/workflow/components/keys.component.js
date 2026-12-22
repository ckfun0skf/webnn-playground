const parse = (text) =>
  String(text)
    .split(",")
    .map((k) => k.trim())
    .filter(Boolean);

const NAMES = { ArrowLeft: "←", ArrowRight: "→", ArrowUp: "↑", ArrowDown: "↓", " ": "Space", "-": "nothing" };

/** @type {import("../sdk").ComponentModule} */
export default {
  label: "Press keys",
  category: "world",
  summary: "Turns the network's moves into key presses for the game you share: the move with the biggest number wins.",
  inputs: [{ name: "moves", type: "vectors", label: "Moves" }],
  outputs: [],
  props: {
    keys: { kind: "text", label: "Keys", default: "ArrowLeft, -, ArrowRight", hint: "One key per move, by name (ArrowLeft, Space, a…); - presses nothing." },
  },
  // The network before it needs one output per key.
  wants: (props) => ({ moves: { size: parse(props.keys).length } }),
  create({ props, inputs }) {
    const keys = parse(props.keys);
    if (keys.length < 2) throw new Error("Give it at least two keys to choose from.");
    if (inputs.moves.size !== keys.length) throw new Error(`It has ${keys.length} keys, but gets ${inputs.moves.size} numbers.`);
    return {
      keys,
      outputs: {},
      info: [keys.map((k) => NAMES[k] ?? k).join(" · ")],
      view({ input }) {
        const moves = input("moves");
        if (!moves) return null;
        return { kind: "bars", title: "Which key it presses", values: moves, labels: keys.map((k) => NAMES[k] ?? k), highlight: moves.indexOf(Math.max(...moves)) };
      },
    };
  },
};
