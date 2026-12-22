import { useEffect, useRef, useState, type ReactNode } from "react";
import { ArrowUpToLine, Check, Dna, ExternalLink, MessageSquare, MonitorUp, MonitorX, Pause, Play, RotateCcw, Sparkles, Square } from "lucide-react";
import { SaveButton } from "../../library/SaveButton";
import { uniqueName } from "../../library/store";
import { LineChart } from "../../ui/LineChart";
import { Segmented, Select, Slider, Toggle, formatNumber } from "../../ui/controls";
import { useCompact } from "../../ui/responsive";
import type { WorldSetting } from "../../workflow/runtime";
import { EnvironmentView } from "../evolution/EnvironmentView";
import { TableButton } from "./TableButton";
import { ScreenFeed } from "./screen";
import { shapeOf, useLab } from "./store";
import { ViewPicture } from "./ViewPicture";

/*
 * Training and running are two things. Train works on a copy of the workflow, and what it finds
 * — the champion, or the weights that fit the examples — goes into the workflow when you apply
 * it. Run uses the workflow on the canvas as it is now.
 */

export function RunPanel({ only }: { only?: "train" | "run" }) {
  const { report, building, tab, training, run } = useLab();
  const s = useLab.getState();
  if (!report) return <div className="wf-run muted">{building ? "Building…" : ""}</div>;
  const shown = only ?? tab;
  const tabs = !only && (
        <div className="wf-tabs" role="tablist">
          <button role="tab" aria-selected={shown === "train"} className={shown === "train" ? "active" : ""} onClick={() => s.setTab("train")}>
            <Dna size={14} />
            Train
            {training && <i className="wf-busy" />}
          </button>
          <button role="tab" aria-selected={shown === "run"} className={shown === "run" ? "active" : ""} onClick={() => s.setTab("run")}>
            <Play size={14} />
            Run
            {run.on && <i className="wf-busy" />}
          </button>
        </div>
  );
  return <div className="wf-run">{shown === "train" ? <Train tabs={tabs} /> : <Run tabs={tabs} />}</div>;
}

/* Train --------------------------------------------------------------------- */

function Train({ tabs }: { tabs: ReactNode }) {
  const { report, building, training, method, loss, scores, stopped, result, replay, watch } = useLab();
  const s = useLab.getState();
  const methods = report!.methods;
  const live = report!.live;
  const sharing = useLab((x) => x.live.sharing);
  // A live workflow learns from the screen you share: nothing to train on until you share one.
  const waiting = method === "evolution" && !!live && !sharing;
  const evolving = method === "evolution";

  if (!methods.includes(method)) 
    return (
      <>
        {tabs}
        <p className="wf-run-hint">{building ? "Building…" : "Nothing to train yet: every component must be connected, with a goal to learn from or a world to play."}</p>
      </>
    );

  return (
    <>
      <div className="wf-run-top">
        {tabs}
        {methods.length > 1 && (
          <Segmented
            value={method}
            onChange={s.setMethod}
            options={[
              { value: "gradient", label: "Gradient descent", tip: "Follows the slopes of a goal's error, found by backpropagation." },
              { value: "evolution", label: "Neuroevolution", tip: "Keeps the best scorers in a world, mutates them, repeats. No slopes needed." },
            ]}
          />
        )}
        <button className={`btn ${training ? "" : "primary"}`} onClick={training ? s.pause : s.train} disabled={building || waiting} title={waiting ? "Share a screen first" : undefined}>
          {training ? <Pause size={15} /> : <Play size={15} fill="currentColor" />}
          {training ? "Pause" : result ? "Resume" : "Start training"}
        </button>
        <button className="icon-btn" onClick={s.restart} disabled={building || (!result && !training)} aria-label="Start training over from new random weights" title="Start training over from new random weights">
          <RotateCcw size={15} />
        </button>
        <span className="wf-run-stat">
          {!evolving && loss.x.length > 0 && (
            <>
              step <b>{loss.x.at(-1)}</b> · error <b>{formatNumber(loss.y.at(-1)!)}</b>
            </>
          )}
          {evolving && scores.x.length > 0 && (
            <>
              generation <b>{scores.x.at(-1)}</b> · best <b>{formatNumber(scores.best.at(-1)!)}</b>
            </>
          )}
        </span>
      </div>
      {stopped && <p className="wf-insp-error">{stopped}</p>}
      <Result />
      {live && evolving && <Live />}

      <div className="wf-stage">
        {report!.plays && evolving && watch && (
          <figure className="wf-stage-game">
            <div className="wf-game">{replay ? <EnvironmentView view={replay.frame} compact /> : <p className="wf-run-hint">The best players show here as they train.</p>}</div>
            {replay && (
              <figcaption>
                {replay.champion ? "Champion" : "Best"} of generation <b>{replay.generation}</b> · {formatNumber(replay.score)}
              </figcaption>
            )}
          </figure>
        )}
        {watch && <NetworkPicture />}
        <div className={`wf-run-chart ${(evolving ? scores.x : loss.x).length > 1 ? "" : "empty"}`}>
          {evolving ? (
            scores.x.length > 1 ? (
              <LineChart
                series={[
                  { id: "best", label: "best", color: "#34d399", xs: scores.x, ys: scores.best },
                  { id: "mean", label: "average", color: "#8b7bff", xs: scores.x, ys: scores.mean, dash: [4, 3] },
                ]}
                xLabel="generation"
              />
            ) : (
              <p className="wf-run-hint">Each generation, everyone plays; the best scorers breed the next.</p>
            )
          ) : loss.x.length > 1 ? (
            <LineChart series={[{ id: "loss", label: "error", color: "#8b7bff", xs: loss.x, ys: loss.y }]} logY xLabel="steps" />
          ) : (
            <p className="wf-run-hint">The error should fall as the weights follow their slopes.</p>
          )}
        </div>
      </div>
      <TrainSettings />
    </>
  );
}

/** What training found so far, and the button that puts it into the workflow. */
function Result() {
  const { result } = useLab();
  if (!result) return null;
  return (
    <div className={`wf-result ${result.applied ? "applied" : ""}`}>
      <span>{result.label}</span>
      {result.applied ? (
        <span className="wf-result-done">
          <Check size={14} />
          In the workflow
        </span>
      ) : (
        <button className="btn sm primary" onClick={useLab.getState().apply}>
          <ArrowUpToLine size={14} />
          Apply to the workflow
        </button>
      )}
    </div>
  );
}

const SPEEDS = {
  gradient: [
    { value: "0", label: "Full speed" },
    { value: "100", label: "100 steps a second" },
    { value: "10", label: "10 steps a second" },
    { value: "1", label: "1 step a second" },
  ],
  evolution: [
    { value: "0", label: "Full speed" },
    { value: "60", label: "Every generation, fast" },
    { value: "25", label: "Every generation" },
    { value: "10", label: "Every generation, slow" },
  ],
};

function TrainSettings() {
  const { report, method, gradient, evolution, stopAfter, watch, pace, flow, shapes } = useLab();
  const s = useLab.getState();
  const evolving = method === "evolution";
  const live = !!report!.live;
  // Tables of examples the workflow learns from.
  const tables = evolving ? [] : flow.nodes.flatMap((n) => Object.entries(shapeOf(n.type, shapes)?.props ?? {}).flatMap(([key, d]) => (d.kind === "source" && d.source === "table" ? [{ node: n, key, def: d }] : [])));
  const stops = evolving ? [20, 100, 500] : [1000, 10000, 100000];
  return (
    <>
      {tables.map(({ node, key, def }) => (
        <TableButton key={node.id + key} nodeId={node.id} prop={key} value={String(node.props[key] ?? def.default)} />
      ))}
      <div className="wf-run-settings">
        {!live && <Toggle label="Watch" value={watch} onChange={s.setWatch} hint={evolving ? "Show the best player's games while it trains. Off is a little faster." : "Show the weights changing on the cards while it trains. Off is a little faster."} />}
        {!live && (!evolving || watch) && <Select label="Speed" value={String(pace[method])} options={SPEEDS[method]} onChange={(v) => s.setPace(Number(v))} />}
        {!live && (
          <Select
            label="Stop after"
            value={String(stopAfter)}
            options={[{ value: "0", label: "When I pause" }, ...stops.map((n) => ({ value: String(n), label: `${n.toLocaleString()} ${evolving ? "generations" : "steps"}` }))]}
            onChange={(v) => s.setStopAfter(Number(v))}
          />
        )}
        {evolving ? (
          <>
            <Slider label="Population" value={evolution.population} min={6} max={100} step={2} onChange={(population) => s.setEvolution({ population })} hint="Players in each generation." />
            <Slider label="Kept unchanged" value={Math.min(evolution.elites, evolution.population - 1)} min={0} max={Math.min(20, evolution.population - 1)} step={1} onChange={(elites) => s.setEvolution({ elites })} hint="The best players go on to the next generation as they are." />
            <Slider label="Mutation rate" value={evolution.rate} min={0.01} max={0.5} step={0.01} onChange={(rate) => s.setEvolution({ rate })} hint="The chance that each weight changes in a child." />
            <Slider label="Mutation size" value={evolution.strength} min={0.05} max={1.5} step={0.05} onChange={(strength) => s.setEvolution({ strength })} hint="How far a changed weight moves." />
            {!live && <Slider label="Games each" value={evolution.games ?? 1} min={1} max={5} step={1} onChange={(games) => s.setEvolution({ games })} hint="A player's score is its average over this many games: more is fairer, and slower." />}
            <WorldSettings />
          </>
        ) : (
          <>
            <Slider label="Learning rate" value={gradient.lr} min={0.0001} max={0.1} log onChange={(lr) => s.setGradient({ lr })} />
            <Slider label="Batch" value={gradient.batch} min={4} max={128} step={4} onChange={(batch) => s.setGradient({ batch })} />
          </>
        )}
      </div>
    </>
  );
}

/** The world's own numbers, which its code declares: training and running both follow them. */
function WorldSettings() {
  const { report, evolution } = useLab();
  const set = (w: WorldSetting, v: number) => {
    const s = useLab.getState();
    s.setEvolution({ world: { ...s.evolution.world, [w.key]: Math.round(v) } });
    if (s.run.on) s.startRun();
  };
  return (
    <>
      {report?.plays?.settings.map((w) => (
        <Slider key={w.key} label={w.label} value={evolution.world?.[w.key] ?? w.default} min={w.min} max={w.max} step={w.step ?? 1} log={w.min > 0 && w.max / w.min > 200} onChange={(v) => set(w, v)} />
      ))}
    </>
  );
}

/** On a phone the panel covers the canvas, so the network shows here too. */
function NetworkPicture() {
  const compact = useCompact();
  const views = useLab((x) => x.views);
  if (!compact) return null;
  for (const v of Object.values(views)) {
    const net = "views" in v && v.views.find((x) => x.kind === "network");
    if (net) return <ViewPicture view={{ ...net, title: undefined }} size="full" />;
  }
  return null;
}

/* Run ----------------------------------------------------------------------- */

function Run({ tabs }: { tabs: ReactNode }) {
  const { report, building, result, stopped } = useLab();
  const { ask, writes, plays, live } = report!;
  if (!ask && !writes && !plays && !live) 
    return (
      <>
        {tabs}
        <p className="wf-run-hint">{building ? "Building…" : "Nothing to run yet: connect every component first."}</p>
      </>
    );
  return (
    <>
      <div className="wf-run-top">
        {tabs}
        <Holding />
      </div>
      {result && !result.applied && <Result />}
      {stopped && <p className="wf-insp-error">{stopped}</p>}
      {plays && <Game />}
      {ask && <Ask placeholder={ask} />}
      {writes && <Write />}
      {live && <Live running />}
      {!plays && <NetworkPicture />}
    </>
  );
}

/** Which weights the workflow holds. */
function Holding() {
  const { applied, report } = useLab();
  const s = useLab.getState();
  if (!report!.weights) return null;
  return (
    <div className="wf-holding">
      <span className="muted">Weights</span>
      <b>{applied ? applied.label : "untrained"}</b>
      {applied && (
        <>
          <button className="icon-btn sm" onClick={s.forget} aria-label="Back to untrained weights" title="Back to untrained weights">
            <RotateCcw size={13} />
          </button>
          <SaveButton
            key={applied.label}
            make={async () => {
              const { flow } = useLab.getState();
              return {
                kind: "network",
                name: uniqueName("Lab workflow", "network"),
                summary: `${flow.nodes.length} components · ${formatNumber(report!.weights)} weights · ${applied.label}`,
                origin: "workflow",
                trained: true,
                format: "workflow",
                body: { format: "workflow", flow, weights: await s.weights() },
              };
            }}
          />
        </>
      )}
    </div>
  );
}

/** The workflow plays its world, one game after another. */
function Game() {
  const { run, building } = useLab();
  const s = useLab.getState();
  const best = run.scores.length ? Math.max(...run.scores) : null;
  return (
    <div className="wf-stage run">
      <figure className="wf-stage-game">
        <div className="wf-game">{run.frame ? <EnvironmentView view={run.frame} /> : <p className="wf-run-hint">Start it to watch this network play.</p>}</div>
      </figure>
      <NetworkPicture />
      <div className="wf-stage-side">
        <button className={`btn ${run.on ? "" : "primary"}`} onClick={run.on ? s.stopRun : s.startRun} disabled={building}>
          {run.on ? <Square size={14} fill="currentColor" /> : <Play size={15} fill="currentColor" />}
          {run.on ? "Stop" : "Start"}
        </button>
        <Slider label="Speed" value={run.speed} min={2} max={60} step={1} onChange={s.setSpeed} format={(v) => `${v} a second`} />
        <WorldSettings />
        {best !== null && (
          <dl className="wf-scores">
            <dt>Last game</dt>
            <dd>{formatNumber(run.scores.at(-1)!)}</dd>
            <dt>Average of {run.scores.length}</dt>
            <dd>{formatNumber(run.scores.reduce((a, b) => a + b, 0) / run.scores.length)}</dd>
            <dt>Best</dt>
            <dd>{formatNumber(best)}</dd>
          </dl>
        )}
      </div>
    </div>
  );
}

function Ask({ placeholder }: { placeholder: string }) {
  const [q, setQ] = useState("");
  const [a, setA] = useState<{ text: string; error?: boolean } | null>(null);
  const go = async () => {
    try {
      setA({ text: await useLab.getState().ask("answer", q) });
    } catch (e) {
      setA({ text: (e as Error).message, error: true });
    }
  };
  return (
    <div className="wf-use">
      <MessageSquare size={14} />
      <input className="input" value={q} placeholder={placeholder} onChange={(e) => setQ(e.target.value)} onKeyDown={(e) => e.key === "Enter" && q && go()} aria-label={`Ask: ${placeholder}`} />
      <button className="btn sm" onClick={go} disabled={!q}>
        Ask
      </button>
      {a && <span className={`wf-answer ${a.error ? "error" : ""}`}>{a.text}</span>}
    </div>
  );
}

function Write() {
  const [prompt, setPrompt] = useState("");
  const [text, setText] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const go = async () => {
    setBusy(true);
    try {
      setText(prompt + (await useLab.getState().ask("write", prompt)));
    } catch (e) {
      setText((e as Error).message);
    }
    setBusy(false);
  };
  return (
    <div className="wf-use column">
      <div className="wf-use">
        <Sparkles size={14} />
        <input className="input" value={prompt} placeholder="Start it off (optional)" onChange={(e) => setPrompt(e.target.value)} onKeyDown={(e) => e.key === "Enter" && go()} aria-label="Start of the text" />
        <button className="btn sm" onClick={go} disabled={busy}>
          Write
        </button>
      </div>
      {text !== null && <pre className="wf-written">{text}</pre>}
    </div>
  );
}

/** The screen you share, what the workflow sees of it, and the key it presses. */
function Live({ running }: { running?: boolean }) {
  const { report, training, live, run } = useLab();
  const s = useLab.getState();
  const info = report!.live!;
  const tick = live.tick;
  if (!ScreenFeed.supported()) return <p className="wf-run-hint">This browser can't share a screen.</p>;
  return (
    <div className="wf-use column">
      <div className="wf-use">
        {live.sharing ? (
          <button className="btn sm" onClick={s.stopSharing}>
            <MonitorX size={14} />
            Stop sharing
          </button>
        ) : (
          <button className="btn sm primary" onClick={s.shareScreen}>
            <MonitorUp size={14} />
            Share a screen
          </button>
        )}
        {running && live.sharing && (
          <button className={`btn sm ${run.on ? "" : "primary"}`} onClick={run.on ? s.stopRun : s.startRun}>
            {run.on ? <Square size={13} fill="currentColor" /> : <Play size={14} fill="currentColor" />}
            {run.on ? "Stop" : "Start"}
          </button>
        )}
        {info.keys && (
          <button className="btn sm ghost" onClick={s.openGame} title="A game in its own window that takes the keys the workflow presses: share that window.">
            <ExternalLink size={14} />
            Open the practice game
          </button>
        )}
      </div>
      {live.error && <p className="wf-insp-error">{live.error}</p>}
      {!live.sharing && info.keys && <p className="wf-run-hint">Open the practice game, then share its window. The Lab can see any window you share, but only the practice game takes its keys.</p>}
      {live.sharing && (
        <div className="wf-live">
          <Pixels pixels={live.sees} width={info.width} height={info.height} />
          <div className="wf-live-facts">
            {info.keys && (
              <span className="wf-live-key" aria-live="polite">
                {tick?.key && tick.key !== "-" ? keyName(tick.key) : "·"}
              </span>
            )}
            {(training || run.on) && <span>{tick?.playing ? "Game on" : "Waiting for a game"}</span>}
            {training && tick?.player !== undefined && (
              <span className="mono">
                player {tick.player + 1} of {tick.population}
              </span>
            )}
            {live.games.length > 0 && <span className="mono">last game {formatNumber(live.games.at(-1)!)}</span>}
            {!info.scored && <span className="muted">Add a referee to learn from its games.</span>}
          </div>
        </div>
      )}
    </div>
  );
}

const KEY_NAMES: Record<string, string> = { ArrowLeft: "←", ArrowRight: "→", ArrowUp: "↑", ArrowDown: "↓", " ": "Space" };
const keyName = (k: string) => KEY_NAMES[k] ?? k;

/** The pixels the workflow sees, drawn large. */
function Pixels({ pixels, width, height }: { pixels: Float32Array | null; width: number; height: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const c = ref.current;
    if (!c || !pixels || pixels.length !== width * height) return;
    c.width = width;
    c.height = height;
    const ctx = c.getContext("2d")!;
    const img = ctx.createImageData(width, height);
    for (let i = 0; i < pixels.length; i += 1) {
      const v = Math.round(pixels[i] * 255);
      img.data.set([v, v, v, 255], i * 4);
    }
    ctx.putImageData(img, 0, 0);
  }, [pixels, width, height]);
  return <canvas ref={ref} className="wf-live-pixels" aria-label="What the workflow sees" style={{ aspectRatio: `${width} / ${height}` }} />;
}
