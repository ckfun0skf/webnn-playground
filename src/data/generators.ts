import { Registry, type Descriptor } from "../core/registry";
import addSource from "./generators/add.generator.js?raw";
import circleSource from "./generators/circle.generator.js?raw";
import poleSource from "./generators/pole-teacher.generator.js?raw";
import sentencesSource from "./generators/sentences.generator.js?raw";
import timesSource from "./generators/times.generator.js?raw";

/** Starting points for examples written as code. */
export interface GeneratorTemplate extends Descriptor {
  /** What the code makes: a table of examples or text. */
  makes: "table" | "text";
  hint: string;
  source: string;
  count: number;
}

export const generatorTemplates = new Registry<GeneratorTemplate>("generator template");

generatorTemplates.register({ id: "add", label: "Add two numbers", makes: "table", hint: "a, b → sum", source: addSource, count: 400 });
generatorTemplates.register({ id: "circle", label: "Inside the circle", makes: "table", hint: "x, y → inside or outside", source: circleSource, count: 500 });
generatorTemplates.register({ id: "pole", label: "Pole-balancing teacher", makes: "table", hint: "A rule that balances the pole, as examples", source: poleSource, count: 600 });
generatorTemplates.register({ id: "sentences", label: "Simple sentences", makes: "text", hint: "A tiny grammar of endless sentences", source: sentencesSource, count: 600 });
generatorTemplates.register({ id: "times", label: "Times tables", makes: "text", hint: "7 x 8 = 56 — the next token is the answer", source: timesSource, count: 1500 });
