import { Tensor, add, createRng, noGrad } from "../core/tensor";
import type { Module } from "../core/nn";
import { optimizers, type Optimizer } from "../core/optim";
import { inputOf, order, wireInto, type NodeDoc, type Workflow } from "./graph";
import { createToolkit } from "./toolkit";
import { defaultProps, type ComponentModule, type Game, type Instance, type Learns, type Meta, type RunInfo, type Targets, type Tokens, type Value, type View } from "./sdk";

/*
 * Runs a workflow: builds every component in order, then trains it — by gradient descent when
 * some goal gives an error to shrink, by neuroevolution when a world gives a score or a referee
 * scores live games — and uses it: answering a question, writing text, or playing. Plain
 * TypeScript with no DOM, so the same code runs in the Lab's worker and in tests.
 */

export type Method = "gradient" | "evolution";

export interface NodeReport {
  outputs: Record<string, Meta>;
  info: string[];
  /** How many numbers it learns. */
  weights: number;
  learns: Learns;
  error?: string;
}

export interface BuildReport {
  nodes: Record<string, NodeReport>;
  methods: Method[];
  weights: number;
  /** What to type to ask the workflow something, when it answers questions. */
  ask?: string;
  /** Whether it writes text. */
  writes: boolean;
  /** A world's screen or senses and moves, when it plays one. */
  plays?: { name: string; moves: number; settings: WorldSetting[] };
  /**
   * Live: it watches frames fed from outside (a shared screen). `scored` when a referee says
   * when games start and end, which is what neuroevolution needs; `keys` when it presses keys.
   */
  live?: { width: number; height: number; fps: number; scored: boolean; keys?: string[] };
}

/** Weights by component, one entry per `nn.param` in the order they were made. */
export type Weights = Record<string, { shape: number[]; data: number[] }[]>;

/** What one live frame did. */
export interface LiveTick {
  /** The key its moves press now ("-" or null: none). */
  key: string | null;
  moves: number[];
  playing: boolean;
  /** Evolving: the player on now (from 0), of how many. */
  player?: number;
  population?: number;
  /** A game just ended with this score. */
  ended?: number;
  /** The last game of a generation just ended. */
  generation?: Generation;
}

/** A component's pictures, or why it couldn't draw them. */
export type NodeViews = { views: View[] } | { error: string };

/** The numbers of the first example in a value. */
function firstExample(v: Value | undefined): number[] | undefined {
  if (v === undefined || typeof v === "string") return undefined;
  if (v instanceof Tensor) {
    const per = v.shape.length > 1 ? v.size / v.shape[0] : v.size;
    return Array.from(v.data.subarray(0, per));
  }
  if ("ids" in v) return Array.from((v as Tokens).ids.subarray(0, v.shape[1]));
  const t = v as Targets;
  if (t.classes) return [t.classes[0]];
  return t.numbers ? firstExample(t.numbers) : undefined;
}

const VIEW_KINDS = new Set(["network", "heatmap", "image", "bars", "game", "drawing"]);

interface Built {
  node: NodeDoc;
  mod: ComponentModule;
  instance: Instance;
  params: Tensor[];
  modules: Module[];
  learns: Learns;
}

/** Loads a JavaScript module from its source (a blob URL in a worker, a data URL in tests). */
export type Loader = (code: string) => Promise<Record<string, unknown>>;

/** Data the Lab looked up for `source` props, by node id and prop name. */
export type Sources = Record<string, Record<string, unknown>>;

export interface EvolutionSettings {
  population: number;
  /** Chance that each weight changes in a child. */
  rate: number;
  /** How much a changed weight moves (standard deviation). */
  strength: number;
  /** How many of the best go on unchanged. */
  elites: number;
  /** Games each player plays; its score is their average (default 1). */
  games?: number;
  /** The world's own settings, by key (see `BuildReport.plays.settings`). */
  world?: Record<string, number>;
}

/** A number a world lets you set, as its code declares it. */
export interface WorldSetting {
  key: string;
  label: string;
  default: number;
  min: number;
  max: number;
  step?: number;
}

export interface PlayOptions {
  /** Keep every frame. */
  record?: boolean;
  maxSteps?: number;
  /** The world's own settings. */
  world?: Record<string, number>;
  /** Called after each frame, for a game to watch as it is played; return false to stop it. */
  onFrame?: (frame: unknown) => Promise<boolean> | boolean;
}

export interface Generation {
  generation: number;
  best: number;
  mean: number;
  /** Best ever, and its game, frame by frame, to replay. */
  bestEver: number;
  frames?: unknown[];
}

const allows = (learns: Learns, m: Method) => learns === "both" || learns === m;
const hash = (s: string) => [...s].reduce((h, c) => (h * 31 + c.charCodeAt(0)) >>> 0, 7);

export class Runtime {
  private built = new Map<string, Built>();
  private nodes: NodeDoc[] = [];
  private optimizer: Optimizer | null = null;
  private random = createRng(1);
  private worlds = new Map<string, Record<string, unknown>>();
  steps = 0;
  /** What every component got and made in the last run, for views. */
  private lastValues: Map<string, Record<string, Value>> | null = null;
  /** One example, fixed, that views show passing through (when the workflow has examples). */
  private probe: Map<string, Record<string, Value>> | null = null;
  /** What the world last drew. */
  private frame: unknown;

  constructor(
    private readonly flow: Workflow,
    private readonly modules: Record<string, ComponentModule>,
    private readonly sources: Sources,
    private readonly load: Loader,
    private readonly seed = 1,
  ) {}

  private lookup = (type: string) => this.modules[type];

  async build(): Promise<BuildReport> {
    const report: Record<string, NodeReport> = {};
    const fail = (n: NodeDoc, error: string) => (report[n.id] = { outputs: {}, info: [], weights: 0, learns: "none", error });
    this.nodes = order(this.flow, this.lookup);
    for (const n of this.flow.nodes) if (!this.nodes.includes(n)) fail(n, "It sits in a loop.");

    for (const node of this.nodes) {
      const mod = this.modules[node.type];
      if (!mod) {
        fail(node, "Unknown component.");
        continue;
      }
      const props = { ...defaultProps(mod), ...node.props };
      const inputs: Record<string, Meta> = {};
      const data: Record<string, unknown> = { ...this.sources[node.id] };
      const missing: string[] = [];
      let waiting = false;
      for (const p of mod.inputs) {
        if (p.loop) continue;
        const w = wireInto(this.flow, node.id, p.name);
        if (!w) {
          missing.push(p.label ?? p.name);
          continue;
        }
        const up = this.built.get(w.from.node);
        const meta = up?.instance.outputs[w.from.port];
        if (!up) waiting = true;
        else if (!meta) missing.push(p.label ?? p.name);
        else {
          inputs[p.name] = meta;
          if (p.type === "text") data[p.name] = up.instance.data?.[w.from.port];
        }
      }
      if (waiting) {
        fail(node, "Waiting for the components before it.");
        continue;
      }
      if (missing.length) {
        fail(node, `Connect its ${missing.join(" and ").toLowerCase()}.`);
        continue;
      }
      // What the components after it need from its outputs (a world's number of moves).
      const wants: Record<string, Meta> = {};
      for (const w of this.flow.wires)
        if (w.from.node === node.id) {
          const down = this.flow.nodes.find((x) => x.id === w.to.node);
          const dm = down && this.modules[down.type];
          const want = dm?.wants?.({ ...defaultProps(dm), ...down!.props }, this.sources[down!.id] ?? {})[w.to.port];
          if (want) wants[w.from.port] = want;
        }
      try {
        const { nn, params, modules } = createToolkit(this.seed + hash(node.id));
        const instance = await mod.create({ props, inputs, data, wants, nn });
        const learns = params.length ? (instance.learns ?? "both") : "none";
        this.built.set(node.id, { node, mod, instance, params, modules, learns });
        report[node.id] = { outputs: instance.outputs, info: instance.info ?? [], weights: params.reduce((s, p) => s + p.size, 0), learns };
      } catch (e) {
        fail(node, e instanceof Error ? e.message : String(e));
      }
    }

    // A loop wire must bring a world exactly one number per move.
    for (const w of this.flow.wires) {
      const down = this.built.get(w.to.node);
      if (!down || !inputOf(down.mod, w.to.port)?.loop) continue;
      const need = down.instance.world?.outputSize;
      const got = this.built.get(w.from.node)?.instance.outputs[w.from.port]?.size;
      if (need && got !== undefined && got !== need) report[w.to.node] = { ...report[w.to.node], error: `It has ${need} moves, but gets ${got} numbers.` };
    }

    const ok = Object.values(report).every((r) => !r.error) && this.flow.nodes.length > 0;
    const all = [...this.built.values()];
    if (ok) {
      const pick = createRng(this.seed + 99);
      const given = new Map<string, Record<string, Value>>();
      try {
        for (const b of all) if (b.instance.sample) given.set(b.node.id, b.instance.sample(1, pick));
        this.probe = given.size ? given : null;
      } catch {
        this.probe = null;
      }
    }
    const methods: Method[] = [];
    const world = all.find((b) => b.instance.world);
    const worldLooped = world && this.flow.wires.some((w) => w.to.node === world.node.id);
    if (ok && all.some((b) => b.instance.loss) && all.some((b) => b.instance.sample) && all.some((b) => b.params.length && allows(b.learns, "gradient"))) methods.push("gradient");
    if (ok && world && worldLooped && all.some((b) => b.params.length && allows(b.learns, "evolution"))) methods.push("evolution");
    const settings = world ? await this.worldSettings(world.instance.world!.source) : [];
    const feeder = all.find((b) => b.instance.feed);
    const scored = !!feeder && all.some((b) => b.instance.referee);
    if (ok && scored && !methods.includes("evolution") && all.some((b) => b.params.length && allows(b.learns, "evolution"))) methods.push("evolution");
    const keys = all.find((b) => b.instance.keys)?.instance.keys;
    const asker = all.find((b) => b.instance.encode && b.instance.ask);
    const goal = all.find((b) => b.instance.answer);
    return {
      nodes: report,
      methods,
      weights: all.reduce((s, b) => s + b.params.reduce((t, p) => t + p.size, 0), 0),
      ask: ok && asker && goal ? asker.instance.ask : undefined,
      writes: ok && !!goal && !!this.writer(),
      plays: ok && world && worldLooped ? { name: String(world.instance.info?.[0] ?? "World"), moves: world.instance.world!.outputSize, settings } : undefined,
      live: ok && feeder ? { width: feeder.instance.feed!.width, height: feeder.instance.feed!.height, fps: feeder.instance.feed!.fps, scored, keys } : undefined,
    };
  }

  /* ---------------------------------------------------------------- */
  /* Running                                                           */
  /* ---------------------------------------------------------------- */

  /** A component's inputs from the values so far; null if one is missing (unless `partial`: a goal answers without the answers). */
  private inputsOf(b: Built, values: Map<string, Record<string, Value>>, partial = false): Record<string, Value> | null {
    const inputs: Record<string, Value> = {};
    for (const p of b.mod.inputs) {
      if (p.loop) continue;
      const w = wireInto(this.flow, b.node.id, p.name);
      const v = w && values.get(w.from.node)?.[w.from.port];
      if (v === undefined) {
        if (partial && p.type === "targets") continue;
        return null;
      }
      inputs[p.name] = v;
    }
    return inputs;
  }

  /** Runs every component it can, from the values given to some of them. */
  run(given: Map<string, Record<string, Value>>, training: boolean, live?: Omit<RunInfo, "training">): Map<string, Record<string, Value>> {
    const values = new Map(given);
    for (const node of this.nodes) {
      const b = this.built.get(node.id);
      if (!b || values.has(node.id) || !b.instance.forward) continue;
      const inputs = this.inputsOf(b, values);
      if (!inputs) continue;
      for (const m of b.modules) m.train(training);
      values.set(node.id, b.instance.forward(inputs, { training, ...live }));
    }
    this.lastValues = values;
    return values;
  }

  private trainable(m: Method) {
    return [...this.built.values()].filter((b) => b.params.length && allows(b.learns, m));
  }

  /** One step of gradient descent on a random batch; returns the error. */
  trainStep(batch: number, lr: number): number {
    if (!this.optimizer) {
      const adam = optimizers.get("adam");
      const hyper = Object.fromEntries(Object.entries(adam.hyper).map(([k, d]) => [k, d.default]));
      this.optimizer = adam.create(this.trainable("gradient").flatMap((b) => b.params), { ...hyper, lr });
    }
    this.optimizer.lr = lr;
    const given = new Map<string, Record<string, Value>>();
    for (const b of this.built.values()) if (b.instance.sample) given.set(b.node.id, b.instance.sample(batch, this.random));
    const values = this.run(given, true);
    let total: Tensor | null = null;
    for (const b of this.built.values()) {
      if (!b.instance.loss) continue;
      const inputs = this.inputsOf(b, values);
      if (inputs) total = total ? add(total, b.instance.loss(inputs)) : b.instance.loss(inputs);
    }
    if (!total) return NaN;
    this.optimizer.zeroGrad();
    total.backward();
    this.clip(1);
    this.optimizer.step();
    this.steps += 1;
    return total.data[0];
  }

  /** Scales all slopes down together when they get too steep, so one bad batch can't blow up training. */
  private clip(max: number) {
    const params = this.trainable("gradient").flatMap((b) => b.params);
    let sq = 0;
    for (const p of params) if (p.grad) for (const g of p.grad) sq += g * g;
    const norm = Math.sqrt(sq);
    if (norm > max) for (const p of params) if (p.grad) for (let i = 0; i < p.grad.length; i += 1) p.grad[i] *= max / norm;
  }

  /** The answer to a typed question, in words. */
  answer(question: string): string {
    const asker = [...this.built.values()].find((b) => b.instance.encode && b.instance.ask);
    const goal = [...this.built.values()].find((b) => b.instance.answer);
    if (!asker || !goal) throw new Error("This workflow doesn't answer questions.");
    return noGrad(() => {
      const values = this.run(new Map([[asker.node.id, asker.instance.encode!(question)]]), false);
      const inputs = this.inputsOf(goal, values, true);
      if (!inputs) throw new Error("The question doesn't reach the goal.");
      return asker.instance.decode!(goal.instance.answer!(inputs).data);
    });
  }

  private writer(): Built | undefined {
    return [...this.built.values()].find((b) => b.instance.encode && b.instance.decode && Object.values(b.instance.outputs).some((m) => m.vocab && m.seq));
  }

  /** Writes `length` tokens after `prompt`, one at a time, each picked from the predicted odds. */
  write(prompt: string, length: number, temperature = 0.8): string {
    const tok = this.writer();
    const goal = [...this.built.values()].find((b) => b.instance.answer);
    if (!tok || !goal) throw new Error("This workflow doesn't write.");
    const port = Object.keys(tok.instance.outputs).find((k) => tok.instance.outputs[k].seq)!;
    const T = tok.instance.outputs[port].seq!;
    const start = (tok.instance.encode!(prompt)[port] as Tokens).ids;
    const ids = start.length ? Array.from(start) : [0];
    const fresh: number[] = [];
    return noGrad(() => {
      for (let k = 0; k < length; k += 1) {
        const window = ids.slice(-T);
        const values = this.run(new Map([[tok.node.id, { [port]: { ids: Int32Array.from(window), shape: [1, window.length] } as Tokens }]]), false);
        const inputs = this.inputsOf(goal, values, true);
        if (!inputs) throw new Error("The text doesn't reach the goal.");
        const logits = goal.instance.answer!(inputs);
        const V = logits.shape[logits.shape.length - 1];
        const row = logits.data.subarray(logits.size - V);
        const next = pick(row, temperature, this.random);
        ids.push(next);
        fresh.push(next);
      }
      return tok.instance.decode!(fresh);
    });
  }

  /* ---------------------------------------------------------------- */
  /* Neuroevolution                                                    */
  /* ---------------------------------------------------------------- */

  private population: Float32Array[] = [];
  private generation = 0;
  private bestEver = -Infinity;
  private champion: Float32Array | null = null;
  /** Mid-generation: the weights are some player's, not the champion's. */
  private evolving = false;

  private genes() {
    return this.trainable("evolution");
  }

  private read(): Float32Array {
    const params = this.genes().flatMap((b) => b.params);
    const out = new Float32Array(params.reduce((s, p) => s + p.size, 0));
    let o = 0;
    for (const p of params) {
      out.set(p.data, o);
      o += p.size;
    }
    return out;
  }

  private write_(genome: Float32Array) {
    let o = 0;
    for (const p of this.genes().flatMap((b) => b.params)) {
      p.data.set(genome.subarray(o, o + p.size));
      o += p.size;
    }
  }

  /** A child: each component mutates its own slice of the genome, its own way if it says how. */
  private mutate(genome: Float32Array, s: EvolutionSettings): Float32Array {
    const child = genome.slice();
    let o = 0;
    for (const b of this.genes()) {
      const slices = b.params.map((p) => {
        const v = child.subarray(o, o + p.size);
        o += p.size;
        return v;
      });
      if (b.instance.mutate) b.instance.mutate(slices, this.random, s.rate, s.strength);
      else for (const v of slices) for (let i = 0; i < v.length; i += 1) if (this.random() < s.rate) v[i] += this.random.normal() * s.strength;
    }
    return child;
  }

  private async worldModule(source: string) {
    let m = this.worlds.get(source);
    if (!m) {
      m = await this.load(source);
      if (typeof m.sessionStart !== "function") throw new Error("A world's code must export sessionStart(ctx).");
      this.worlds.set(source, m);
    }
    return m as { sessionStart(ctx: unknown): Promise<void>; playgroundDefinition?: { parameters?: { key: string; default: unknown }[] } };
  }

  /** The numbers a world's code lets people set. */
  private async worldSettings(source: string): Promise<WorldSetting[]> {
    try {
      const list = ((await this.worldModule(source)).playgroundDefinition?.parameters ?? []) as (WorldSetting & { type?: string })[];
      return list.filter((p) => p.type === "number" && [p.default, p.min, p.max].every(Number.isFinite)).map(({ key, label, default: d, min, max, step }) => ({ key, label, default: d, min, max, step }));
    } catch {
      return []; // Its code fails to load: playing it says why.
    }
  }

  /** What the network does when the world shows it `input`. */
  private act(world: Built, input: readonly number[]): number[] {
    const w = world.instance.world!;
    const port = w.screen ? "screen" : "sees";
    const values = this.run(new Map([[world.node.id, { [port]: new Tensor(Float32Array.from(input), [1, input.length]) }]]), false);
    const moves = wireInto(this.flow, world.node.id, "moves");
    const out = moves && (values.get(moves.from.node)?.[moves.from.port] as Tensor | undefined);
    return out ? Array.from(out.data) : new Array(w.outputSize).fill(0);
  }

  /** Plays one game with the current weights; returns its score and, if asked, every frame. */
  async play(seed: number, { record = false, maxSteps = 3000, world: settings, onFrame }: PlayOptions = {}): Promise<{ fitness: number; frames: unknown[] }> {
    const world = [...this.built.values()].find((b) => b.instance.world);
    if (!world) throw new Error("This workflow has no world.");
    const w = world.instance.world!;
    const mod = await this.worldModule(w.source);
    const defaults = Object.fromEntries((mod.playgroundDefinition?.parameters ?? []).map((p) => [p.key, p.default]));
    const random = createRng(seed);
    const frames: unknown[] = [];
    let fitness: number | null = null;
    let steps = 0;
    const signal = { aborted: false };
    let drawn = false;
    // Shows a new frame, if there is one, before the game goes on.
    const show = async () => {
      if (!drawn || !onFrame) return;
      drawn = false;
      if ((await onFrame(this.frame)) === false) signal.aborted = true;
    };
    const ctx = {
      network: { predict: async (input: readonly number[]) => noGrad(() => this.act(world, input)) },
      finish: async (r: { fitness: number }) => void (fitness = Number(r.fitness)),
      report: () => {},
      render: (view: unknown) => {
        this.frame = view;
        drawn = true;
        if (record) frames.push(view);
      },
      random: () => random(),
      step: async () => {
        await show();
        return !signal.aborted && (steps += 1) < maxSteps;
      },
      yield: show,
      signal,
      session: { sessionId: `s${seed}`, generation: this.generation, candidateIndex: 0, seed },
      config: { ...defaults, ...w.config, ...settings, randomSeed: seed },
    };
    await mod.sessionStart(ctx);
    await show();
    return { fitness: fitness ?? 0, frames };
  }

  private seedPopulation(s: EvolutionSettings) {
    if (this.population.length) return;
    const start = this.read();
    this.population = [start, ...Array.from({ length: s.population - 1 }, () => this.mutate(start, { ...s, rate: 1, strength: 0.5 }))];
  }

  /** Breeds one generation: everyone plays the same game, the best breed the next. */
  async evolve(s: EvolutionSettings, record = true): Promise<Generation> {
    this.seedPopulation(s);
    const seed = this.seed * 1000 + this.generation * 10;
    const games = Math.min(10, Math.max(1, Math.round(s.games ?? 1)));
    const scores: number[] = [];
    this.evolving = true;
    let frames: unknown[] | undefined;
    let ranking: ReturnType<Runtime["rank"]>;
    try {
      for (const genome of this.population) {
        this.write_(genome);
        let sum = 0;
        for (let g = 0; g < games; g += 1) sum += (await this.play(seed + g, { world: s.world })).fitness;
        scores.push(sum / games);
      }
      ranking = this.rank(scores);
      this.write_(ranking.best.g);
      if (record) frames = (await this.play(seed, { record, world: s.world })).frames;
    } finally {
      this.evolving = false;
    }
    const { best, ranked } = ranking;
    this.breed(ranked, s);
    return { generation: this.generation, best: best.f, mean: scores.reduce((a, b) => a + b, 0) / scores.length, bestEver: this.bestEver, frames };
  }

  private rank(scores: number[]) {
    const ranked = this.population.map((g, i) => ({ g, f: scores[i] ?? -Infinity })).sort((a, b) => b.f - a.f);
    const best = ranked[0];
    if (best.f > this.bestEver || !this.champion) {
      this.bestEver = best.f;
      this.champion = best.g;
    }
    return { best, ranked };
  }

  private breed(ranked: { g: Float32Array; f: number }[], s: EvolutionSettings) {
    // Next generation: the elites as they are, the rest children of tournament winners.
    const pickParent = () => {
      let w = ranked[Math.floor(this.random() * ranked.length)];
      for (let k = 0; k < 2; k += 1) {
        const c = ranked[Math.floor(this.random() * ranked.length)];
        if (c.f > w.f) w = c;
      }
      return w.g;
    };
    const next = ranked.slice(0, Math.min(s.elites, s.population - 1)).map((r) => r.g);
    while (next.length < s.population) {
      const a = pickParent();
      const b = pickParent();
      const child = a.map((v, i) => (this.random() < 0.5 ? v : b[i]));
      next.push(this.mutate(child, s));
    }
    this.population = next;
    this.generation += 1;
    // Between generations, the network holds the best weights so far.
    this.write_(this.champion!);
  }

  /* ---------------------------------------------------------------- */
  /* Live: frames fed from outside, games a referee scores             */
  /* ---------------------------------------------------------------- */

  private live = { player: 0, scores: [] as number[], playing: false, evolving: false };

  /**
   * Runs one frame: the pixels go in, the moves come out. With `evolve`, every player in the
   * population plays one game in turn, as the referee starts and ends them; when the last game
   * of a generation ends, the best breed the next.
   */
  tick(pixels: Float32Array, time: number, evolve: EvolutionSettings | null): LiveTick {
    const all = [...this.built.values()];
    const feeder = all.find((b) => b.instance.feed);
    if (!feeder) throw new Error("This workflow has no screen to watch.");
    const live = this.live;
    if (evolve && !live.evolving) {
      this.seedPopulation(evolve);
      live.player = Math.min(live.player, this.population.length - 1);
      this.write_(this.population[live.player]);
      live.evolving = true;
    } else if (!evolve && live.evolving) {
      live.evolving = false;
      if (this.champion) this.write_(this.champion);
    }

    let ended: number | undefined;
    const game: Game = {
      get playing() {
        return live.playing;
      },
      start() {
        if (live.playing) return;
        live.playing = true;
      },
      over(fitness: number) {
        if (!live.playing) return;
        live.playing = false;
        ended = Number.isFinite(Number(fitness)) ? Number(fitness) : 0;
      },
    };
    const { port, width, height } = feeder.instance.feed!;
    const values = noGrad(() => this.run(new Map([[feeder.node.id, { [port]: new Tensor(Float32Array.from(pixels), [1, width * height]) }]]), false, { time, game }));

    let key: string | null = null;
    let moves: number[] = [];
    const presser = all.find((b) => b.instance.keys);
    const pressed = presser && (this.inputsOf(presser, values)?.moves as Tensor | undefined);
    if (pressed) {
      moves = Array.from(pressed.data);
      key = presser.instance.keys![moves.indexOf(Math.max(...moves))] ?? null;
    }

    const out: LiveTick = { key, moves, playing: live.playing };
    if (ended !== undefined) out.ended = ended;
    if (live.evolving && evolve) {
      if (ended !== undefined) {
        live.scores[live.player] = ended;
        live.player += 1;
        if (live.player >= this.population.length) {
          const scores = live.scores.slice(0, this.population.length);
          const { best, ranked } = this.rank(scores);
          this.breed(ranked, evolve);
          out.generation = { generation: this.generation, best: best.f, mean: scores.reduce((a, b) => a + b, 0) / scores.length, bestEver: this.bestEver };
          live.player = 0;
          live.scores = [];
        }
        this.write_(this.population[live.player]);
      }
      out.player = live.player;
      out.population = this.population.length;
    }
    return out;
  }

  /* ---------------------------------------------------------------- */
  /* Views                                                             */
  /* ---------------------------------------------------------------- */

  /** Whether any component shows itself. */
  get viewing(): boolean {
    return [...this.built.values()].some((b) => b.instance.view);
  }

  /**
   * Every component's pictures, made from its weights now and one example passing through:
   * the fixed example when the workflow has examples, else what it last saw (a game, a frame).
   * `last`: what it last saw either way, such as the question just asked.
   */
  views(last = false): Record<string, NodeViews> {
    const out: Record<string, NodeViews> = {};
    const viewers = [...this.built.values()].filter((b) => b.instance.view);
    if (!viewers.length) return out;
    noGrad(() => {
      let values = this.lastValues ?? new Map<string, Record<string, Value>>();
      if (this.probe && !(last && this.lastValues)) {
        try {
          values = this.run(this.probe, false);
        } catch {
          // A broken run still leaves the weights to show.
        }
      }
      for (const b of viewers) {
        try {
          const inputs = this.inputsOf(b, values, true) ?? {};
          const outputs = values.get(b.node.id) ?? {};
          const made = b.instance.view!({ inputs, outputs, frame: b.instance.world ? this.frame : undefined, input: (p) => firstExample(inputs[p]), output: (p) => firstExample(outputs[p]) });
          const list = (Array.isArray(made) ? made : made ? [made] : []).filter((v) => v && VIEW_KINDS.has(v.kind));
          out[b.node.id] = { views: list };
        } catch (e) {
          out[b.node.id] = { error: e instanceof Error ? e.message : String(e) };
        }
      }
    });
    return out;
  }

  /* ---------------------------------------------------------------- */
  /* Saving and loading weights                                        */
  /* ---------------------------------------------------------------- */

  /** Every component's weights: the best player's, after neuroevolution. */
  weights(): Weights {
    const playing = (this.live.evolving || this.evolving) && this.champion ? this.read() : null;
    if (playing) this.write_(this.champion!);
    const out: Weights = {};
    for (const b of this.built.values()) if (b.params.length) out[b.node.id] = b.params.map((p) => ({ shape: [...p.shape], data: Array.from(p.data) }));
    if (playing) this.write_(playing);
    return out;
  }

  /** Puts saved weights back, where a component and its weights still have the same shape; returns how many components got theirs. */
  setWeights(saved: Weights): number {
    let n = 0;
    for (const [id, list] of Object.entries(saved)) {
      const b = this.built.get(id);
      if (!b || b.params.length !== list.length || b.params.some((p, i) => p.size !== list[i].data.length)) continue;
      b.params.forEach((p, i) => p.data.set(list[i].data));
      n += 1;
    }
    return n;
  }
}

/** Picks a token from logits, softened or sharpened by temperature. */
function pick(logits: ArrayLike<number>, temperature: number, random: () => number): number {
  const t = Math.max(0.05, temperature);
  let max = -Infinity;
  for (let i = 0; i < logits.length; i += 1) max = Math.max(max, logits[i]);
  const p = Array.from(logits, (v) => Math.exp((v - max) / t));
  const total = p.reduce((a, b) => a + b, 0);
  let r = random() * total;
  for (let i = 0; i < p.length; i += 1) if ((r -= p[i]) <= 0) return i;
  return p.length - 1;
}
