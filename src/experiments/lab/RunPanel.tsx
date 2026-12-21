import { useEffect, useRef, useState } from "react";
import { Dna, ExternalLink, Gamepad2, MessageSquare, MonitorUp, MonitorX, Pause, Play, RotateCcw, Sparkles, TrendingDown } from "lucide-react";
import { SaveButton } from "../../library/SaveButton";
import { uniqueName } from "../../library/store";
import { LineChart } from "../../ui/LineChart";
import { Segmented, Slider, formatNumber } from "../../ui/controls";
import { EnvironmentView } from "../evolution/EnvironmentView";
import { ScreenFeed } from "./screen";
import { useLab } from "./store";

/** Train the workflow and use it: the chart, then asking, writing or playing. */
export function RunPanel() {
  const { report, building, training, method, gradient, evolution, loss, scores, stopped } = useLab();
  const s = useLab.getState();
  const methods = report?.methods ?? [];
  const live = report?.live;
  const sharing = useLab((x) => x.live.sharing);
  const ready = methods.includes(method);
  // A live workflow learns from the screen you share: nothing to train on until you share one.
  const waiting = method === "evolution" && !!live && !sharing;
  const trained = loss.x.length > 0 || scores.x.length > 0;

  if (!report) return <div className="wf-run muted">{building ? "Building…" : ""}</div>;

  return (
    <div className="wf-run">
      <div className="wf-run-top">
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
        {methods.length === 1 && (
          <span className="wf-method">
            {method === "gradient" ? <TrendingDown size={14} /> : <Dna size={14} />}
            {method === "gradient" ? "Gradient descent" : "Neuroevolution"}
          </span>
        )}
        <button className={`btn ${training ? "" : "primary"}`} onClick={training ? s.pause : s.train} disabled={!ready || building || waiting} title={waiting ? "Share a screen first" : undefined}>
          {training ? <Pause size={15} /> : <Play size={15} fill="currentColor" />}
          {training ? "Pause" : "Train"}
        </button>
        <button className="icon-btn" onClick={s.restart} disabled={building} aria-label="Start over with new weights" title="Start over with new weights">
          <RotateCcw size={15} />
        </button>
        <span className="wf-run-stat">
          {method === "gradient" ? (
            loss.x.length ? (
              <>
                step <b>{loss.x.at(-1)}</b> · error <b>{formatNumber(loss.y.at(-1)!)}</b>
              </>
            ) : null
          ) : scores.x.length ? (
            <>
              generation <b>{scores.x.at(-1)}</b> · best <b>{formatNumber(scores.best.at(-1)!)}</b>
            </>
          ) : null}
        </span>
        {trained && !training && (
          <SaveButton
            make={async () => {
              const { flow } = useLab.getState();
              const weights = await s.weights();
              const result = method === "gradient" ? `error ${formatNumber(loss.y.at(-1)!)}` : `best ${formatNumber(Math.max(...scores.best))}`;
              return {
                kind: "network",
                name: uniqueName("Lab workflow", "network"),
                summary: `${flow.nodes.length} components · ${formatNumber(report.weights)} weights · ${result}`,
                origin: "workflow",
                trained: true,
                format: "workflow",
                body: { format: "workflow", flow, weights },
              };
            }}
          />
        )}
      </div>
      {!methods.length && <p className="wf-run-hint">{building ? "Building…" : "Nothing to train yet: every component must be connected, with a goal to learn from or a world to play."}</p>}
      {stopped && <p className="wf-insp-error">{stopped}</p>}

      {ready && (
        <div className="wf-run-body">
          <div className="wf-run-chart">
            {method === "gradient" ? (
              loss.x.length > 1 ? (
                <LineChart series={[{ id: "loss", label: "error", color: "#8b7bff", xs: loss.x, ys: loss.y }]} logY xLabel="steps" />
              ) : (
                <p className="wf-run-hint">Press Train: the error should fall as the weights follow their slopes.</p>
              )
            ) : scores.x.length > 1 ? (
              <LineChart
                series={[
                  { id: "best", label: "best", color: "#34d399", xs: scores.x, ys: scores.best },
                  { id: "mean", label: "average", color: "#8b7bff", xs: scores.x, ys: scores.mean, dash: [4, 3] },
                ]}
                xLabel="generation"
              />
            ) : (
              <p className="wf-run-hint">{live ? "Press Train: each player plays one game in turn, the referee scores it, and the best breed the next generation." : "Press Train: each generation plays the world, and the best scorers breed the next."}</p>
            )}
          </div>
          <div className="wf-run-settings">
            {method === "gradient" ? (
              <>
                <Slider label="Learning rate" value={gradient.lr} min={0.0001} max={0.1} log onChange={(lr) => s.setGradient({ lr })} />
                <Slider label="Batch" value={gradient.batch} min={4} max={128} step={4} onChange={(batch) => s.setGradient({ batch })} />
              </>
            ) : (
              <>
                <Slider label="Population" value={evolution.population} min={6} max={100} step={2} onChange={(population) => s.setEvolution({ population })} />
                <Slider label="Mutation rate" value={evolution.rate} min={0.01} max={0.5} step={0.01} onChange={(rate) => s.setEvolution({ rate })} />
                <Slider label="Mutation size" value={evolution.strength} min={0.05} max={1.5} step={0.05} onChange={(strength) => s.setEvolution({ strength })} />
              </>
            )}
          </div>
        </div>
      )}
      <Use />
    </div>
  );
}

/** Ask it, let it write, or watch it play — whichever the workflow does. */
function Use() {
  const { report, frames } = useLab();
  if (!report) return null;
  return (
    <>
      {report.ask && <Ask placeholder={report.ask} />}
      {report.writes && <Write />}
      {report.plays && <Replay frames={frames} />}
      {report.live && <Live />}
    </>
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

/** The best player of the last generation, game frame by frame. */
function Replay({ frames }: { frames: unknown[] | null }) {
  const [own, setOwn] = useState<unknown[] | null>(null);
  const shown = own ?? frames;
  const [i, setI] = useState(0);
  useEffect(() => setOwn(null), [frames]);
  useEffect(() => {
    setI(0);
    if (!shown?.length) return;
    const t = setInterval(() => setI((k) => (k + 1 < shown.length ? k + 1 : k)), 90);
    return () => clearInterval(t);
  }, [shown]);
  return (
    <div className="wf-use column">
      <div className="wf-use">
        <Gamepad2 size={14} />
        <span className="muted">{frames ? "The best player of the last generation" : "Its game shows here once it trains"}</span>
        <button className="btn sm" onClick={async () => setOwn(await useLab.getState().play())}>
          Play a new game
        </button>
      </div>
      {shown?.length ? (
        <div className="wf-replay">
          <EnvironmentView view={shown[Math.min(i, shown.length - 1)]} compact />
        </div>
      ) : null}
    </div>
  );
}

/** The screen you share, what the workflow sees of it, and the key it presses. */
function Live() {
  const { report, training, live } = useLab();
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
            <span>{tick?.playing ? "Game on" : "Waiting for a game"}</span>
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
