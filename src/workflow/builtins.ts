import type { ComponentModule } from "./sdk";
import answer from "./components/answer.component.js";
import answerCode from "./components/answer.component.js?raw";
import embedding from "./components/embedding.component.js";
import embeddingCode from "./components/embedding.component.js?raw";
import examples from "./components/examples.component.js";
import examplesCode from "./components/examples.component.js?raw";
import network from "./components/network.component.js";
import networkCode from "./components/network.component.js?raw";
import nextToken from "./components/next-token.component.js";
import nextTokenCode from "./components/next-token.component.js?raw";
import screenEncoder from "./components/screen-encoder.component.js";
import screenEncoderCode from "./components/screen-encoder.component.js?raw";
import text from "./components/text.component.js";
import textCode from "./components/text.component.js?raw";
import tokenizer from "./components/tokenizer.component.js";
import tokenizerCode from "./components/tokenizer.component.js?raw";
import transformer from "./components/transformer.component.js";
import transformerCode from "./components/transformer.component.js?raw";
import keys from "./components/keys.component.js";
import keysCode from "./components/keys.component.js?raw";
import referee from "./components/referee.component.js";
import refereeCode from "./components/referee.component.js?raw";
import sharedScreen from "./components/shared-screen.component.js";
import sharedScreenCode from "./components/shared-screen.component.js?raw";
import world from "./components/world.component.js";
import worldCode from "./components/world.component.js?raw";

/**
 * The built-in components, with their source: they are written against the same contract as
 * the ones you write, so you can read any of them and start your own from a copy.
 */
export const BUILTINS: Record<string, { module: ComponentModule; code: string }> = {
  examples: { module: examples, code: examplesCode },
  network: { module: network, code: networkCode },
  answer: { module: answer, code: answerCode },
  text: { module: text, code: textCode },
  tokenizer: { module: tokenizer, code: tokenizerCode },
  embedding: { module: embedding, code: embeddingCode },
  transformer: { module: transformer, code: transformerCode },
  "next-token": { module: nextToken, code: nextTokenCode },
  referee: { module: referee, code: refereeCode },
  world: { module: world, code: worldCode },
  "screen-encoder": { module: screenEncoder, code: screenEncoderCode },
  "shared-screen": { module: sharedScreen, code: sharedScreenCode },
  keys: { module: keys, code: keysCode },
};

export const builtinModules = (): Record<string, ComponentModule> => Object.fromEntries(Object.entries(BUILTINS).map(([k, v]) => [k, v.module]));

/** The starting code for a component of your own. */
export const CUSTOM_TEMPLATE = `export default {
  label: "My layer",
  category: "custom",
  summary: "Multiplies by weights it learns, then bends.",
  inputs: [{ name: "in", type: "vectors", label: "In" }],
  outputs: [{ name: "out", type: "vectors", label: "Out" }],
  // Settings: each copy of this component on the canvas keeps its own values, edited in its
  // panel. Kinds: number, select, boolean, text, color, source. card: true shows it on the card.
  props: {
    size: { kind: "number", label: "Neurons", default: 8, min: 1, max: 128, step: 1, card: true },
    bend: {
      kind: "select",
      label: "Bend",
      default: "tanh",
      options: [
        { value: "tanh", label: "tanh" },
        { value: "relu", label: "ReLU" },
        { value: "sigmoid", label: "sigmoid" },
      ],
      card: true,
    },
  },
  create({ props, inputs, nn }) {
    // nn.param makes a weight that learns: slopes reach it by backpropagation,
    // because the forward pass below uses nn's tensor operations.
    const w = nn.param([inputs.in.size, props.size], "xavier");
    const b = nn.param([props.size], "zeros");
    return {
      outputs: { out: { size: props.size } },
      info: [\`\${inputs.in.size} → \${props.size}\`],
      forward: ({ in: x }) => ({ out: nn.act(props.bend, nn.add(nn.matmul(x, w), b)) }),
      // Optional — how it looks, on its card and in its settings, redrawn as it trains.
      // Return a picture as data: "network", "heatmap", "image", "bars", or a "drawing" of
      // circles, lines, rects and text. input(port) / output(port) give one example's numbers.
      view: ({ output }) => [
        { kind: "heatmap", title: "Its weights", rows: inputs.in.size, cols: props.size, values: w.data },
        { kind: "bars", title: "What it hands on, for one example", values: output("out") ?? [] },
      ],
      // Optional — how neuroevolution changes it. Without it, weights get a little noise.
      // mutate(weights, random, rate, strength) { … },
      // Optional — "both" (default), "gradient", "evolution" or "none".
      // learns: "both",
    };
  },
};
`;
