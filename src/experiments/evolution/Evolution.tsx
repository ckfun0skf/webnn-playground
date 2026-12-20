import { lazy, Suspense, useEffect, useMemo, useRef, useState } from "react";
import { Code2, Cpu, Dices, Dna, Download, Eye, Play, Settings2, Square, Trophy, X } from "lucide-react";
import { create } from "zustand";
import { useCommands } from "../../app/commands";
import { createMLP, type ActivationFunction, type MLPNetwork } from "../../core/model";
import { downloadNetworkFile, exportOnnxNetwork } from "../../core/model/io";
import { createSeededRandom } from "../../playground/runtime/random";
import { runPlaygroundSession } from "../../playground/runtime";
import { PLAYGROUND_TEMPLATES } from "../../playground/templates";
import type { InferenceBackend } from "../../playground/api";
import { DEFAULT_NEUROEVOLUTION_CONFIG, evaluationSeed, runNeuroevolution, type GenerationSummary, type NeuroevolutionConfig } from "../../training/neuroevolution";
import { divergingCss, useSize } from "../../ui/canvas";
import { formatNumber, Panel, Segmented, Select, Slider, Stat, TipLabel, tipProps } from "../../ui/controls";
import { Legend, LineChart } from "../../ui/LineChart";
import { CompactPage, useCompact } from "../../ui/responsive";
import { EnvironmentView } from "./EnvironmentView";
import "./evolution.css";

const CodeEditor = lazy(() => import("./CodeEditor"));

const HIDDEN_PRESETS: Record<string, number[]> = { none: [], "8": [8], "16": [16], "16-8": [16, 8], "24-12": [24, 12] };
const HIDDEN_ORDER = ["none", "8", "16", "16-8", "24-12"];
const WEBNN = typeof navigator !== "undefined" && "ml" in navigator;
const SOURCE_KEY = "webnn-playground:evolution:source";

interface EvoState {
  template: string;
  source: string;
  hidden: string;
  activation: ActivationFunction;
  config: NeuroevolutionConfig;
  envParams: Record<string, number>;
  backend: InferenceBackend;
  view: "population" | "code";
  set(patch: Partial<Omit<EvoState, "set">>): void;
}

const savedSource = (() => {
  try {
    return JSON.parse(localStorage.getItem(SOURCE_KEY) ?? "null") as { template: string; source?: string } | null;
  } catch {
    return null;
  }
})();
const initialTemplate = PLAYGROUND_TEMPLATES.find((t) => t.id === (savedSource?.template ?? "snake")) ?? PLAYGROUND_TEMPLATES[1];

const useEvo = create<EvoState>((set) => ({
  template: initialTemplate.id,
  source: savedSource?.source ?? initialTemplate.source,
  hidden: "16",
  activation: "tanh",
  config: {
    ...DEFAULT_NEUROEVOLUTION_CONFIG,
    populationSize: 48,
    generations: 60,
    eliteCount: 4,
    mutationRate: 0.15,
    mutationScale: 0.4,
    maxConcurrentEvaluations: Math.max(1, Math.min(8, Math.floor((navigator.hardwareConcurrency || 4) / 2))),
  },
  envParams: Object.fromEntries(initialTemplate.parameters.map((p) => [p.key, Number(p.default)])),
  backend: "javascript",
  view: "population",
  set: (patch) =>
    set((s) => {
      const next = { ...s, ...patch };
      if (patch.source !== undefined || patch.template !== undefined) {
        // Persist only edited code, so unedited templates pick up upstream improvements.
        const pristine = PLAYGROUND_TEMPLATES.find((t) => t.id === next.template)?.source === next.source;
        if (pristine) localStorage.setItem(SOURCE_KEY, JSON.stringify({ template: next.template }));
        else localStorage.setItem(SOURCE_KEY, JSON.stringify({ template: next.template, source: next.source }));
      }
      return patch;
    }),
}));

/** Read input/output sizes from the source's `playgroundDefinition`, falling back to the template. */
function dimensionsOf(source: string, templateId: string): { inputSize: number; outputSize: number } {
  const t = PLAYGROUND_TEMPLATES.find((x) => x.id === templateId)!;
  const inputSize = Number(/inputSize\s*:\s*(\d+)/.exec(source)?.[1] ?? t.inputSize);
  const outputSize = Number(/outputSize\s*:\s*(\d+)/.exec(source)?.[1] ?? t.outputSize);
  return { inputSize, outputSize };
}

/* ------------------------------------------------------------------ */

function MLPGraph({ network }: { network: MLPNetwork }) {
  const [wrap, size] = useSize<HTMLDivElement>();
  const cols = [network.inputSize, ...network.layers.map((l) => l.units)];
  const W = size.width;
  const H = size.height;
  const x = (i: number) => 14 + (i / (cols.length - 1)) * (W - 28);
  const y = (i: number, j: number) => {
    const n = cols[i];
    const gap = Math.min(16, (H - 20) / Math.max(1, n - 1));
    return H / 2 + (j - (n - 1) / 2) * gap;
  };
  let maxW = 1e-6;
  for (const l of network.layers) for (const row of l.weights) for (const w of row) maxW = Math.max(maxW, Math.abs(w));
  return (
    <div ref={wrap} className="mlp-graph">
      {W > 0 && (
        <svg width={W} height={H}>
          {network.layers.map((layer, li) =>
            layer.weights.map((row, out) =>
              row.map((w, inp) => (
                <line key={`${li}-${out}-${inp}`} x1={x(li)} y1={y(li, inp)} x2={x(li + 1)} y2={y(li + 1, out)} stroke={divergingCss(w / maxW, 0.15 + 0.7 * Math.abs(w / maxW))} strokeWidth={0.4 + 2 * Math.abs(w / maxW)} />
              )),
            ),
          )}
          {cols.map((n, i) => Array.from({ length: n }, (_, j) => <circle key={`${i}-${j}`} cx={x(i)} cy={y(i, j)} r={3.2} fill="#0b0e16" stroke={i === 0 ? "#94a3b8" : i === cols.length - 1 ? "#34d399" : "#8b7bff"} strokeWidth={1.4} />))}
        </svg>
      )}
    </div>
  );
}

interface Run {
  history: GenerationSummary[];
  generation: number;
  evaluated: number;
  best: { network: MLPNetwork; fitness: number; generation: number; seed: number } | null;
  views: Map<number, unknown>;
  fitness: Map<number, number>;
  error: string | null;
}

/** Column count that makes `n` square cells as large as possible inside a W×H box. */
function bestColumns(n: number, W: number, H: number, gap: number) {
  if (W <= 0 || H <= 0) return Math.ceil(Math.sqrt(n * 1.6));
  let best = 1;
  let bestCell = 0;
  for (let c = 1; c <= n; c += 1) {
    const rows = Math.ceil(n / c);
    const cell = Math.min((W - gap * (c - 1)) / c, (H - gap * (rows - 1)) / rows);
    if (cell > bestCell) {
      bestCell = cell;
      best = c;
    }
  }
  return best;
}

export default function Evolution() {
  const s = useEvo();
  const t = PLAYGROUND_TEMPLATES.find((x) => x.id === s.template)!;
  const dims = useMemo(() => dimensionsOf(s.source, s.template), [s.source, s.template]);
  const [running, setRunning] = useState(false);
  const [, force] = useState(0);
  const run = useRef<Run>({ history: [], generation: 0, evaluated: 0, best: null, views: new Map(), fitness: new Map(), error: null });
  const abort = useRef<AbortController | null>(null);
  const [replayView, setReplayView] = useState<unknown>(null);
  const [replaying, setReplaying] = useState(false);
  const replayAbort = useRef<AbortController | null>(null);

  // Throttled UI refresh while evolving.
  useEffect(() => {
    if (!running) return;
    const id = setInterval(() => force((n) => n + 1), 120);
    return () => clearInterval(id);
  }, [running]);

  useEffect(
    () => () => {
      abort.current?.abort("left page");
      replayAbort.current?.abort("left page");
    },
    [],
  );

  const enterGeneration = (generation: number) => {
    const r = run.current;
    if (generation > r.generation) {
      r.generation = generation;
      r.views = new Map();
      r.fitness = new Map();
    }
  };

  const start = async () => {
    replayAbort.current?.abort("Evolution started");
    const controller = new AbortController();
    abort.current = controller;
    run.current = { history: [], generation: 0, evaluated: 0, best: null, views: new Map(), fitness: new Map(), error: null };
    setRunning(true);
    try {
      const initial = createMLP({
        name: `${t.name} agent`,
        inputSize: dims.inputSize,
        layers: [...HIDDEN_PRESETS[s.hidden].map((units) => ({ units, activation: s.activation })), { units: dims.outputSize, activation: "linear" as const }],
        random: createSeededRandom(s.config.seed),
      });
      await runNeuroevolution({
        initialNetwork: initial,
        environmentSource: s.source,
        config: s.config,
        configForEnvironment: { ...s.envParams, inputSize: dims.inputSize, outputSize: dims.outputSize, renderIntervalMs: 60 },
        inferenceBackend: s.backend,
        signal: controller.signal,
        onPopulationRender: (generation, index, view) => {
          enterGeneration(generation);
          if (generation === run.current.generation) run.current.views.set(index, view);
        },
        onCandidate: (c) => {
          const r = run.current;
          enterGeneration(c.generation);
          r.evaluated += 1;
          r.fitness.set(c.candidateIndex, c.fitness);
          if (!c.error && (!r.best || c.fitness > r.best.fitness)) r.best = { network: c.network, fitness: c.fitness, generation: c.generation, seed: evaluationSeed(Number(s.envParams.randomSeed ?? s.config.environmentSeed), c.generation) };
        },
        onGeneration: (summary) => {
          run.current.history = [...run.current.history, summary];
        },
      });
    } catch (error) {
      if (!controller.signal.aborted) run.current.error = error instanceof Error ? error.message : String(error);
    } finally {
      setRunning(false);
      force((n) => n + 1);
    }
  };

  const stop = () => abort.current?.abort("Stopped");

  /** Replays the champion's own evaluation episode, or a new random board when `fresh`. */
  const replay = async (fresh = false) => {
    const best = run.current.best;
    if (!best) return;
    const seed = fresh ? Math.floor(Math.random() * 2 ** 31) : best.seed;
    replayAbort.current?.abort("Replay restarted");
    const controller = new AbortController();
    replayAbort.current = controller;
    setReplaying(true);
    try {
      await runPlaygroundSession({
        source: s.source,
        network: best.network,
        session: { sessionId: "replay", generation: best.generation, candidateIndex: 0, seed },
        config: { ...s.envParams, randomSeed: seed, inputSize: dims.inputSize, outputSize: dims.outputSize, stepDelayMs: 70 },
        inferenceBackend: s.backend,
        signal: controller.signal,
        onRender: setReplayView,
      });
    } catch {
      /* cancelled or failed; the last frame stays visible */
    } finally {
      if (replayAbort.current === controller) setReplaying(false);
    }
  };

  const r = run.current;
  const last = r.history.at(-1);
  const pop = s.config.populationSize;
  const compact = useCompact();
  const [gridRef, gridSize] = useSize<HTMLDivElement>();
  const gridPad = compact ? 16 : 24;
  const gridCols = useMemo(() => bestColumns(pop, gridSize.width - gridPad, gridSize.height - gridPad, compact ? 6 : 8), [pop, gridSize, gridPad, compact]);

  useCommands("evolution", [
    { id: "evo-run", label: running ? "Stop evolution" : "Start evolution", group: "Neuroevolution", icon: running ? Square : Play, keys: "space", run: () => (running ? stop() : void start()) },
    { id: "evo-replay", label: "Watch the champion", group: "Neuroevolution", icon: Eye, keys: "w", run: () => void replay(), enabled: !!r.best },
    { id: "evo-code", label: s.view === "code" ? "Show population" : "Edit environment code", group: "Neuroevolution", icon: Code2, keys: "e", run: () => s.set({ view: s.view === "code" ? "population" : "code" }) },
  ]);

  const setConfig = (patch: Partial<NeuroevolutionConfig>) => s.set({ config: { ...s.config, ...patch } });
  const chart = useMemo(() => {
    const xs = r.history.map((h) => h.generation + 1);
    return [
      { id: "best", label: "Best", color: "#34d399", xs, ys: r.history.map((h) => h.bestFitness), width: 2 },
      { id: "mean", label: "Mean", color: "#8b7bff", xs, ys: r.history.map((h) => h.meanFitness) },
      { id: "worst", label: "Worst", color: "#fb7185", xs, ys: r.history.map((h) => Math.max(h.worstFitness, -1e6)), dash: [4, 3] },
    ];
  }, [r.history]);

  const templateSelect = (
    <Select
      label={compact ? "Environment" : undefined}
      value={s.template}
      onChange={(id) => {
        const nt = PLAYGROUND_TEMPLATES.find((x) => x.id === id)!;
        s.set({ template: id, source: nt.source, envParams: Object.fromEntries(nt.parameters.map((p) => [p.key, Number(p.default)])) });
      }}
      options={PLAYGROUND_TEMPLATES.map((x) => ({ value: x.id, label: x.name, hint: `${x.inputSize} inputs → ${x.outputSize} outputs` }))}
    />
  );
  const playButton = (
    <button className={`play-btn ${running ? "running" : ""}`} onClick={() => (running ? stop() : void start())} {...tipProps(<TipLabel label={running ? "Stop" : "Evolve"} keys="space" />)}>
      {running ? <Square size={16} fill="currentColor" /> : <Play size={19} fill="currentColor" style={{ marginLeft: 2 }} />}
    </button>
  );
  const side = (
    <aside className="evo-side">
      <Panel title="Agent network">
        <div className="stack">
          <div className="field">
            <span className="field-label">Hidden layers</span>
            <Segmented value={s.hidden} onChange={(v) => s.set({ hidden: v })} options={HIDDEN_ORDER.map((k) => ({ value: k, label: k === "none" ? "—" : k }))} />
          </div>
          <Select label="Activation" value={s.activation} onChange={(v) => s.set({ activation: v })} options={(["tanh", "relu", "sigmoid", "linear"] as const).map((a) => ({ value: a, label: a }))} />
        </div>
      </Panel>
      <Panel title="Evolution">
        <div className="stack">
          <Slider label="Population" value={s.config.populationSize} min={4} max={96} step={4} onChange={(v) => setConfig({ populationSize: Math.round(v), eliteCount: Math.min(s.config.eliteCount, Math.round(v) - 1) })} format={(v) => String(Math.round(v))} />
          <Slider label="Generations" value={s.config.generations} min={1} max={300} step={1} onChange={(v) => setConfig({ generations: Math.round(v) })} format={(v) => String(Math.round(v))} />
          <Slider label="Elites kept" value={s.config.eliteCount} min={1} max={Math.max(1, Math.min(12, s.config.populationSize - 1))} step={1} onChange={(v) => setConfig({ eliteCount: Math.round(v) })} format={(v) => String(Math.round(v))} />
          <Slider label="Mutation rate" value={s.config.mutationRate} min={0} max={1} step={0.01} onChange={(v) => setConfig({ mutationRate: v })} hint="Probability that each weight is perturbed" />
          <Slider label="Mutation scale" value={s.config.mutationScale} min={0.01} max={2} step={0.01} onChange={(v) => setConfig({ mutationScale: v })} hint="Standard deviation of each perturbation" />
          <Slider label="Crossover rate" value={s.config.crossoverRate} min={0} max={1} step={0.05} onChange={(v) => setConfig({ crossoverRate: v })} />
        </div>
      </Panel>
      {(compact || t.parameters.length > 0) && (
        <Panel title="Environment">
          <div className="stack">
            {compact && templateSelect}
            {t.parameters.map((p) => (
              <Slider
                key={p.key}
                label={p.label}
                value={s.envParams[p.key] ?? Number(p.default)}
                min={p.type === "randomSeed" ? 0 : (p.min ?? 0)}
                max={p.type === "randomSeed" ? 9999 : Math.min(p.max ?? 1000, 2000)}
                step={p.step ?? 1}
                hint={p.description}
                format={(v) => String(Math.round(v))}
                onChange={(v) => s.set({ envParams: { ...s.envParams, [p.key]: Math.round(v) } })}
              />
            ))}
          </div>
        </Panel>
      )}
      <Panel title="Runtime" icon={<Cpu size={13} />}>
        <div className="stack">
          <Slider label="Parallel workers" value={s.config.maxConcurrentEvaluations} min={1} max={Math.max(2, navigator.hardwareConcurrency || 8)} step={1} onChange={(v) => setConfig({ maxConcurrentEvaluations: Math.round(v) })} format={(v) => String(Math.round(v))} hint="Candidates evaluated simultaneously, each in its own Web Worker" />
          {WEBNN && (
            <Select
              label="Inference backend"
              value={s.backend}
              onChange={(v) => s.set({ backend: v })}
              options={[
                { value: "javascript", label: "JavaScript", hint: "Reference CPU implementation" },
                { value: "auto", label: "WebNN · auto", hint: "Browser picks the device" },
                { value: "high-performance", label: "WebNN · high performance", hint: "GPU preference" },
                { value: "low-power", label: "WebNN · low power", hint: "NPU preference where available" },
              ]}
            />
          )}
        </div>
      </Panel>
    </aside>
  );
  const codeEditor = (
    <div className="panel evo-main">
      <div className="evo-code">
        <Suspense fallback={null}>
          <CodeEditor value={s.source} onChange={(v) => s.set({ source: v })} />
        </Suspense>
      </div>
    </div>
  );
  const population = (
    <div ref={gridRef} className="pop-grid" style={{ gridTemplateColumns: `repeat(${gridCols}, minmax(0, 1fr))` }}>
      {Array.from({ length: pop }, (_, i) => {
        const f = r.fitness.get(i);
        const isBest = f !== undefined && r.best?.generation === r.generation && f === r.best.fitness;
        return (
          <div key={i} className={`pop-cell ${f !== undefined ? "done" : ""} ${isBest ? "best" : ""}`}>
            <EnvironmentView view={r.views.get(i) ?? null} compact />
            <span className="pop-label mono">
              {!compact && `#${i + 1}`}
              {f !== undefined && <b>{compact ? f.toFixed(f >= 10 ? 0 : 1) : formatNumber(f)}</b>}
            </span>
          </div>
        );
      })}
    </div>
  );
  const fitnessChart = (
    <Panel title="Fitness per generation" className="evo-chart" bodyClass="fill-body" actions={<Legend items={chart.map((c) => ({ label: c.label, color: c.color, dash: !!c.dash }))} />}>
      <LineChart series={chart} xLabel="generation" />
    </Panel>
  );
  const champion = (
    <Panel
      title="Champion"
      icon={<Trophy size={13} />}
      className="evo-champion"
      bodyClass="evo-champion-body"
      actions={
        r.best ? (
          <span style={{ display: "flex", gap: 4 }}>
            <button className="icon-btn sm" onClick={() => downloadNetworkFile(`${t.id}-champion.json`, JSON.stringify(r.best!.network, null, 2), "application/json")} {...tipProps("Download network as JSON")}>
              <Download size={13} />
            </button>
            <button className="btn sm" onClick={() => downloadNetworkFile(`${t.id}-champion.onnx`, exportOnnxNetwork(r.best!.network) as BlobPart, "application/octet-stream")} {...tipProps("Download network as ONNX")}>
              ONNX
            </button>
          </span>
        ) : undefined
      }
    >
      {r.best ? (
        <>
          <div className="champion-meta">
            <Stat label="Fitness" value={formatNumber(r.best.fitness)} color="var(--good)" />
            <Stat label="Born" value={`gen ${r.best.generation + 1}`} />
            <span className="champion-actions">
              <button className="btn primary sm" onClick={() => void replay()} disabled={replaying} {...tipProps("Replay the episode that earned this score")}>
                <Eye size={13} /> {replaying ? "Playing…" : "Watch"}
              </button>
              <button className="icon-btn sm" onClick={() => void replay(true)} disabled={replaying} {...tipProps("Play on a new random board")}>
                <Dices size={13} />
              </button>
              {replayView ? (
                <button className="icon-btn sm" onClick={() => { replayAbort.current?.abort("closed"); setReplayView(null); }} {...tipProps("Back to the network")}>
                  <X size={13} />
                </button>
              ) : null}
            </span>
          </div>
          <div className="champion-view">{replayView ? <EnvironmentView view={replayView} /> : <MLPGraph network={r.best.network} />}</div>
        </>
      ) : (
        <div className="empty-note">The best agent appears here once evolution starts.</div>
      )}
    </Panel>
  );

  if (compact) {
    return (
      <CompactPage
        page="evolution"
        className="evo-compact"
        toolbar={
          <div className="panel compact-toolbar">
            {playButton}
            <div className="lab-metrics">
              <Stat label="Generation" value={`${r.history.length}`} />
              <Stat label="Best ever" value={r.best ? formatNumber(r.best.fitness) : "—"} color="var(--good)" />
              <Stat label="Gen mean" value={last ? formatNumber(last.meanFitness) : "—"} />
            </div>
          </div>
        }
        sections={[
          { id: "population", label: "Population", icon: Dna, render: () => <section className="panel evo-main">{population}</section> },
          { id: "champion", label: "Champion", icon: Trophy, render: () => (<>{champion}{fitnessChart}</>) },
          { id: "setup", label: "Setup", icon: Settings2, render: () => side },
          { id: "code", label: "Code", icon: Code2, render: () => codeEditor },
        ]}
      />
    );
  }

  return (
    <div className="evo">
      <div className="panel evo-toolbar">
        {playButton}
        <Stat label="Generation" value={`${r.history.length}`} sub={`of ${s.config.generations}`} />
        <Stat label="Evaluated" value={r.evaluated} />
        <div style={{ width: 210 }}>{templateSelect}</div>
        <div className="spacer" />
        {r.error ? (
          <span className="chip" style={{ color: "var(--bad)", borderColor: "rgba(251,113,133,0.4)", maxWidth: 420, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} {...tipProps(r.error)}>
            {r.error}
          </span>
        ) : (
          <div className="lab-metrics">
            <Stat label="Best ever" value={r.best ? formatNumber(r.best.fitness) : "—"} color="var(--good)" />
            <Stat label="Gen mean" value={last ? formatNumber(last.meanFitness) : "—"} />
            <Stat label="Network" value={`${dims.inputSize}→${[...HIDDEN_PRESETS[s.hidden], dims.outputSize].join("→")}`} />
          </div>
        )}
        <Segmented
          value={s.view}
          onChange={(v) => s.set({ view: v })}
          options={[
            { value: "population", label: <><Dna size={13} /> Population</> },
            { value: "code", label: <><Code2 size={13} /> Code</>, tip: <TipLabel label="Environment source" keys="e" /> },
          ]}
        />
      </div>

      {side}

      <section className="panel evo-main">
        {s.view === "code" ? (
          <div className="evo-code">
            <Suspense fallback={null}>
              <CodeEditor value={s.source} onChange={(v) => s.set({ source: v })} />
            </Suspense>
          </div>
        ) : (
          population
        )}
      </section>

      {fitnessChart}

      {champion}
    </div>
  );
}
