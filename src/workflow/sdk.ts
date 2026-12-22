import type { Tensor } from "../core/tensor";
import type { Toolkit } from "./toolkit";

/*
 * The component contract. Every component in a Lab workflow — the built-in tokenizer,
 * embedding and transformer as much as one you write yourself — is a JavaScript module whose
 * default export has this shape. It declares its ports and settings, and `create` builds it:
 * what it hands on to the next component, the weights it learns, and how it computes.
 *
 * Learning comes for free: compute with the `nn` toolkit's tensor operations and every weight
 * made with `nn.param` gets its slope by backpropagation. A component may also say how
 * neuroevolution mutates it (`mutate`); otherwise its weights get a little random noise.
 */

/** What flows along a wire. */
export type PortType = "text" | "tokens" | "vectors" | "targets" | "image";

export interface PortDef {
  name: string;
  type: PortType;
  label?: string;
  /**
   * Closes a loop: a world sends what it sees and reads back what the network does. Loop
   * inputs are read after the rest of the workflow has run, so they don't count as a cycle.
   */
  loop?: boolean;
}

export type PropValue = number | string | boolean;

/**
 * A setting of a component, which the code defines and each copy of it on the canvas keeps its
 * own value of. The Lab draws a field for it; `card: true` also shows it on the component's card.
 */
export type PropDef = (
  | { kind: "number"; label: string; default: number; min: number; max: number; step?: number; log?: boolean }
  | { kind: "select"; label: string; default: string; options: { value: string; label: string }[] }
  | { kind: "boolean"; label: string; default: boolean }
  | { kind: "text"; label: string; default: string; multiline?: boolean }
  /** A colour, as "#rrggbb". */
  | { kind: "color"; label: string; default: string }
  /**
   * Data the Lab looks up for the component before it is built: an example table, a text, or
   * a world's code, from the built-in ones or the Library. The prop's value is the choice's id;
   * `create` receives the data itself in `data[propName]`.
   */
  | { kind: "source"; label: string; source: SourceKind; default: string }
) & {
  /** A line under the field explaining it. */
  hint?: string;
  /** Show the value on the component's card on the canvas. */
  card?: boolean;
};

export type SourceKind = "table" | "text" | "world";

/** What a port carries, as far as the next component needs to know. */
export interface Meta {
  /** Vectors: numbers per item (the last dimension). */
  size?: number;
  /** Vectors and tokens: positions per item (sequences). */
  seq?: number;
  /** Tokens and token targets: how many different tokens there are. */
  vocab?: number;
  /** Targets: what kind of answer. */
  kind?: "numbers" | "classes" | "tokens";
  /** Class targets: the class names. Number targets: the column names. */
  labels?: string[];
  /** Text: its length in characters. */
  length?: number;
  /** Images: pixels across and down (one brightness, 0…1, per pixel). */
  width?: number;
  height?: number;
}

/** Tokens: ids shaped [batch, positions]. */
export interface Tokens {
  ids: Int32Array;
  shape: [number, number];
}

/** Targets: class ids (classes or next tokens), or numbers shaped [batch, size]. */
export interface Targets {
  kind: "numbers" | "classes" | "tokens";
  classes?: Int32Array;
  numbers?: Tensor;
}

export type Value = Tensor | Tokens | Targets | string;

/**
 * Live games: how a component tells the workflow what is happening in a game it watches. A
 * workflow with a component that calls these (a referee) learns by neuroevolution: each player
 * plays one game, and the score it gets at game over decides who breeds.
 */
export interface Game {
  /** Whether a game is on. */
  readonly playing: boolean;
  /** A game has started (ignored while one is on). */
  start(): void;
  /** The game is over, and this was its score (ignored when none is on). */
  over(fitness: number): void;
}

/** Training (weights learn, dropout on) or using (no slopes needed). */
export interface RunInfo {
  training: boolean;
  /** Live: seconds since the frames began. */
  time?: number;
  /** Live: the game being played, for referees to signal. */
  game?: Game;
}

export type Category = "data" | "text" | "network" | "goal" | "world" | "custom";

export interface CreateContext {
  props: Record<string, PropValue>;
  /** What arrives on each connected input. */
  inputs: Record<string, Meta>;
  /** Static data: upstream text, and the data of `source` props. */
  data: Record<string, unknown>;
  /** Sizes the components downstream need from this one's outputs, if any. */
  wants: Record<string, Meta>;
  /** Tensor operations, weights and layers. Weights made here belong to this component. */
  nn: Toolkit;
}

/**
 * How a component's weights learn: by gradient descent, by neuroevolution, both, or neither
 * (frozen, like an encoder trained elsewhere). Default: both.
 */
export type Learns = "both" | "gradient" | "evolution" | "none";

/* ------------------------------------------------------------------ */
/* Views: how a component shows itself                                 */
/* ------------------------------------------------------------------ */

/**
 * A colour: any CSS colour, or a number from −1 to 1 that the Lab colours for you (blue below
 * zero, orange above, brighter further from zero), so every picture reads the same way.
 */
export type ViewColor = string | number;

/** One thing to draw in a `drawing`, in its own units (see `width` and `height`). */
export type ViewShape =
  | { type: "circle"; x: number; y: number; r: number; fill?: ViewColor; stroke?: ViewColor; width?: number; opacity?: number }
  | { type: "line"; x1: number; y1: number; x2: number; y2: number; stroke?: ViewColor; width?: number; opacity?: number }
  | { type: "rect"; x: number; y: number; w: number; h: number; fill?: ViewColor; stroke?: ViewColor; radius?: number; opacity?: number }
  | { type: "text"; x: number; y: number; text: string; size?: number; fill?: ViewColor; anchor?: "start" | "middle" | "end" };

/**
 * A picture of a component, as data: the component makes it beside its code, and the Lab draws
 * it on the component's card and, bigger, in its settings, live while it trains.
 */
export type View = { title?: string } & (
  | {
      /** Neurons in columns, joined by their weights. */
      kind: "network";
      /** Neurons in each column, the inputs first. */
      layers: number[];
      /** Between each column and the next: `layers[i] × layers[i+1]` weights, row by row. */
      weights: ArrayLike<number>[];
      /** Optional: each neuron's output for one example, column by column, the inputs first. */
      activations?: ArrayLike<number>[];
      /** Optional: a name for each column. */
      labels?: string[];
    }
  | {
      /** A grid of numbers as colours: weights, attention, a table. */
      kind: "heatmap";
      rows: number;
      cols: number;
      values: ArrayLike<number>;
      rowLabels?: string[];
      colLabels?: string[];
    }
  /** A picture: one brightness (0…1) per pixel, row by row. */
  | { kind: "image"; width: number; height: number; values: ArrayLike<number> }
  /** One bar per number; `highlight` marks one of them (the chosen move, the right answer). */
  | { kind: "bars"; values: ArrayLike<number>; labels?: string[]; highlight?: number }
  /** A game world's screen: whatever its code last gave to `ctx.render`. */
  | { kind: "game"; frame: unknown }
  /** Anything else: shapes on a `width` × `height` area. */
  | { kind: "drawing"; width: number; height: number; shapes: ViewShape[] }
);

/** What `view` is given: what reached the component and what it made, for one example. */
export interface ViewContext {
  /** The numbers on an input, for the first example of the last run (undefined before any). */
  input(port: string): number[] | undefined;
  /** The numbers on an output, likewise. */
  output(port: string): number[] | undefined;
  /** Every value of the last run, as the component got and made it. */
  inputs: Record<string, Value>;
  outputs: Record<string, Value>;
  /** Worlds: what the world's code last drew with `ctx.render` (undefined before any game). */
  frame?: unknown;
}

export interface Instance {
  /** Which training methods may change this component's weights. */
  learns?: Learns;
  /** What each output port carries. */
  outputs: Record<string, Meta>;
  /** Static outputs (text), handed to downstream components when they are built. */
  data?: Record<string, unknown>;
  /** One or two short lines for the canvas, e.g. "312 tokens". */
  info?: string[];
  /** Data components: a random batch of examples, by output port. */
  sample?(batch: number, random: () => number): Record<string, Value>;
  /** Computes outputs from inputs. Use `nn` operations so slopes flow back through it. */
  forward?(inputs: Record<string, Value>, run: RunInfo): Record<string, Value>;
  /** Goals: the error to make small, from the inputs of one batch. */
  loss?(inputs: Record<string, Value>): Tensor;
  /** Goals: what the workflow answers, for people (a label, a number, the next token's odds). */
  answer?(inputs: Record<string, Value>): Tensor;
  /** Data components: turn a person's input into an output value, and an answer back to words. */
  encode?(input: string): Record<string, Value>;
  decode?(answer: ArrayLike<number>): string;
  /** Data components: what a person types to ask it something, e.g. "study hours, sleep hours". */
  ask?: string;
  /**
   * Worlds: the code of a world that scores the network (neuroevolution). With `screen`, the
   * world shows the network only its screen's pixels, row by row.
   */
  world?: { source: string; inputSize: number; outputSize: number; config: Record<string, unknown>; screen?: { width: number; height: number } };
  /**
   * Live: the Lab feeds this output from outside, frame by frame — a screen you share, as
   * `width` × `height` brightnesses, `fps` times a second.
   */
  feed?: { port: string; width: number; height: number; fps: number };
  /**
   * Live: this component signals games through `run.game` in its `forward`: when one starts,
   * when it is over, and its score. That is what lets a live workflow learn by neuroevolution.
   */
  referee?: boolean;
  /** Live: the key each move presses ("-" for none); the move with the biggest number wins. */
  keys?: string[];
  /**
   * Neuroevolution: change this component's weights a little in a child. Given the weights'
   * numbers (one array per `nn.param`, in the order they were made). Default: each number, with
   * chance `rate`, gets normal noise of size `strength`.
   */
  mutate?(weights: Float32Array[], random: () => number, rate: number, strength: number): void;
  /**
   * Optional: how to show this component — a picture (or several) made from its weights and the
   * example passing through it. Called again and again while it trains, so keep it quick.
   */
  view?(ctx: ViewContext): View | View[] | null | undefined;
}

export interface ComponentModule {
  label: string;
  category: Category;
  /** One plain sentence: what it does. */
  summary: string;
  inputs: PortDef[];
  outputs: PortDef[];
  props: Record<string, PropDef>;
  /** Sizes this component needs on its inputs, so the network before it sizes its last layer to fit. */
  wants?(props: Record<string, PropValue>, data: Record<string, unknown>): Record<string, Meta>;
  create(ctx: CreateContext): Instance | Promise<Instance>;
}

export const PORT_TYPES: Record<PortType, { label: string; color: string; hint: string }> = {
  text: { label: "Text", color: "#f472b6", hint: "A text, as it is." },
  tokens: { label: "Tokens", color: "#fbbf24", hint: "Text cut into numbered pieces." },
  vectors: { label: "Numbers", color: "#8b7bff", hint: "Lists of numbers, one per example (or per position)." },
  targets: { label: "Answers", color: "#34d399", hint: "The right answers to learn from." },
  image: { label: "Image", color: "#22d3ee", hint: "A picture: one brightness per pixel." },
};

export const CATEGORIES: Record<Category, string> = {
  data: "Examples",
  text: "Language",
  network: "Network",
  goal: "Goals",
  world: "Worlds",
  custom: "Your components",
};

export const defaultProps = (m: Pick<ComponentModule, "props">): Record<string, PropValue> =>
  Object.fromEntries(Object.entries(m.props).map(([k, d]) => [k, d.default]));
