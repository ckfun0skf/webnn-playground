import { useEvoProgress } from "./progress";
import { lazy, Suspense, useEffect, useMemo, useRef, useState } from "react";
import { Code2, Cpu, Dices, Dna, Download, Eye, Library, Play, Settings2, Square, Trophy, X } from "lucide-react";
import { useCommands } from "../../app/commands";
import { createMLP, type MLPNetwork } from "../../core/model";
import { traceMLP } from "../../core/engine";
import { downloadNetworkFile, exportOnnxNetwork } from "../../core/model/io";
import { createSeededRandom } from "../../playground/runtime/random";
import { runPlaygroundSession } from "../../playground/runtime";
import { PLAYGROUND_TEMPLATES } from "../../playground/templates";
import { evaluationSeed, runNeuroevolution, type GenerationSummary, type NeuroevolutionConfig } from "../../training/neuroevolution";
import { useSize } from "../../ui/canvas";
import { formatNumber, Panel, Segmented, Select, Slider, Stat, TipLabel, tipProps } from "../../ui/controls";
import { Legend, LineChart } from "../../ui/LineChart";
import { CompactPage, useCompact } from "../../ui/responsive";
import { EnvironmentView } from "./EnvironmentView";
import { LiveNetwork } from "./LiveNetwork";
import { dimensionsOf, HIDDEN_ORDER, HIDDEN_PRESETS, labelsOf, useEvo, WEBNN } from "./store";
import { SaveButton } from "../../library/SaveButton";
import { shapeOf } from "../../library/convert";
import { championAsset, environmentAsset, fits, SeedPicker } from "./library";
import "./evolution.css";

const CodeEditor = lazy(() => import("../../ui/CodeEditor"));

/* ------------------------------------------------------------------ */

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
  const labels = useMemo(() => labelsOf(s.source, dims), [s.source, dims]);
  useEffect(() => useEvoProgress.setState({ template: s.template }), [s.template]);
  const seedFits = !!s.seed && fits(s.seed.network, dims);
  const networkShape = seedFits ? shapeOf(s.seed!.network) : `${dims.inputSize}→${[...HIDDEN_PRESETS[s.hidden], dims.outputSize].join("→")}`;
  const [running, setRunning] = useState(false);
  const [, force] = useState(0);
  const run = useRef<Run>({ history: [], generation: 0, evaluated: 0, best: null, views: new Map(), fitness: new Map(), error: null });
  const abort = useRef<AbortController | null>(null);
  const [replayView, setReplayView] = useState<unknown>(null);
  const [replaying, setReplaying] = useState(false);
  /** Every layer's values for the champion's latest decision while it plays. */
  const [thought, setThought] = useState<number[][] | null>(null);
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

  const closeReplay = () => {
    replayAbort.current?.abort("closed");
    setReplayView(null);
    setThought(null);
  };

  const start = async () => {
    closeReplay();
    const controller = new AbortController();
    abort.current = controller;
    run.current = { history: [], generation: 0, evaluated: 0, best: null, views: new Map(), fitness: new Map(), error: null };
    useEvoProgress.setState({ generation: 0, best: -Infinity });
    setRunning(true);
    try {
      const initial = seedFits
        ? s.seed!.network
        : createMLP({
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
          useEvoProgress.setState({ generation: run.current.history.length, best: run.current.best?.fitness ?? -Infinity });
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
    setThought(null);
    useEvoProgress.setState((p) => ({ replays: p.replays + 1 }));
    try {
      await runPlaygroundSession({
        source: s.source,
        network: best.network,
        session: { sessionId: "replay", generation: best.generation, candidateIndex: 0, seed },
        config: { ...s.envParams, randomSeed: seed, inputSize: dims.inputSize, outputSize: dims.outputSize, stepDelayMs: 70 },
        inferenceBackend: s.backend,
        signal: controller.signal,
        onRender: setReplayView,
        onTrace: (input) => setThought(traceMLP(best.network, input)),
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
    <button className={`play-btn ${running ? "running" : ""}`} data-tour="evo-play" onClick={() => (running ? stop() : void start())} {...tipProps(<TipLabel label={running ? "Stop" : "Evolve"} keys="space" />)}>
      {running ? <Square size={16} fill="currentColor" /> : <Play size={19} fill="currentColor" style={{ marginLeft: 2 }} />}
    </button>
  );
  const side = (
    <aside className="evo-side">
      <Panel title="Agent network">
        <div className="stack">
          {seedFits ? (
            <div className="seed-chip">
              <Library size={14} />
              <span>
                Starting from <b>{s.seed!.name}</b>
                <span className="mono muted">{networkShape}</span>
              </span>
              <button className="icon-btn sm" onClick={() => s.set({ seed: null })} aria-label="Start from random weights" {...tipProps("Start from random weights")}>
                <X size={13} />
              </button>
            </div>
          ) : (
            <>
              <div className="field">
                <span className="field-label">Hidden layers</span>
                <Segmented value={s.hidden} onChange={(v) => s.set({ hidden: v })} options={HIDDEN_ORDER.map((k) => ({ value: k, label: k === "none" ? "—" : k }))} />
              </div>
              <Select label="Activation" value={s.activation} onChange={(v) => s.set({ activation: v })} options={(["tanh", "relu", "sigmoid", "linear"] as const).map((a) => ({ value: a, label: a }))} />
            </>
          )}
          <SeedPicker inputs={dims.inputSize} outputs={dims.outputSize} current={seedFits ? s.seed!.id : null} onPick={(seed) => s.set({ seed })} />
        </div>
      </Panel>
      <Panel title="Evolution" tour="evo-settings">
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
        <Panel title="Environment" tour="evo-environment">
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
    <div ref={gridRef} className="pop-grid" data-tour="evo-population" style={{ gridTemplateColumns: `repeat(${gridCols}, minmax(0, 1fr))` }}>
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
    <Panel title="Fitness per generation" tour="evo-fitness" className="evo-chart" bodyClass="fill-body" actions={<Legend items={chart.map((c) => ({ label: c.label, color: c.color, dash: !!c.dash }))} />}>
      <LineChart series={chart} xLabel="generation" />
    </Panel>
  );
  const champion = (
    <Panel
      title="Champion"
      tour="evo-champion"
      icon={<Trophy size={13} />}
      className="evo-champion"
      bodyClass="evo-champion-body"
      actions={
        r.best ? (
          <span style={{ display: "flex", gap: 4 }}>
            <SaveButton key={`${r.best.generation}-${r.best.fitness}`} label="Save" tip="Save the champion to your library" make={() => championAsset(r.best!, t.name, t.id, s.source)} />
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
            </span>
          </div>
          <div className="champion-view">
            <LiveNetwork network={r.best.network} inputLabels={labels.inputs} outputLabels={labels.outputs} compact />
          </div>
        </>
      ) : (
        <div className="empty-note">The best agent appears here once evolution starts.</div>
      )}
    </Panel>
  );

  const out = thought?.at(-1);
  const choice = out && labels.outputs ? labels.outputs[out.indexOf(Math.max(...out))] : null;
  const theater =
    r.best && replayView ? (
      <div className="evo-theater">
        <div className="theater-bar">
          <Trophy size={14} className="theater-icon" />
          <b>Champion</b>
          <span className="mono muted">
            gen {r.best.generation + 1} · fitness {formatNumber(r.best.fitness)}
          </span>
          <span className="spacer" />
          {choice && (
            <span className="theater-choice">
              {compact ? "" : "Choosing "}
              <b>{choice}</b>
            </span>
          )}
          <button className="icon-btn sm" onClick={() => void replay()} disabled={replaying} aria-label="Replay" {...tipProps("Replay the episode that earned this score")}>
            <Eye size={14} />
          </button>
          <button className="icon-btn sm" onClick={() => void replay(true)} disabled={replaying} aria-label="New board" {...tipProps("Play on a new random board")}>
            <Dices size={14} />
          </button>
          <button className="icon-btn sm" onClick={closeReplay} aria-label="Close" {...tipProps("Stop watching")}>
            <X size={14} />
          </button>
        </div>
        <div className="theater-stage">
          <div className="theater-game">
            <EnvironmentView view={replayView} />
          </div>
          <div className="theater-brain">
            <LiveNetwork network={r.best.network} values={thought} inputLabels={labels.inputs} outputLabels={labels.outputs} compact={compact} />
          </div>
        </div>
      </div>
    ) : null;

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
          { id: "champion", label: "Champion", icon: Trophy, render: () => (theater ? <section className="panel evo-main">{theater}</section> : <>{champion}{fitnessChart}</>) },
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
        <div style={{ width: 210 }} data-tour="evo-environment">{templateSelect}</div>
        <div className="spacer" />
        {r.error ? (
          <span className="chip" style={{ color: "var(--bad)", borderColor: "rgba(251,113,133,0.4)", maxWidth: 420, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} {...tipProps(r.error)}>
            {r.error}
          </span>
        ) : (
          <div className="lab-metrics">
            <Stat label="Best ever" value={r.best ? formatNumber(r.best.fitness) : "—"} color="var(--good)" />
            <Stat label="Gen mean" value={last ? formatNumber(last.meanFitness) : "—"} />
            <Stat label="Network" value={networkShape} />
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
        {theater ? (
          theater
        ) : s.view === "code" ? (
          <div className="evo-code">
            <div className="evo-code-bar">
              <SaveButton key={s.source.length} label="Save code" tip="Save this environment to your library" make={() => environmentAsset(t.name, s.source, t.id)} />
            </div>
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
