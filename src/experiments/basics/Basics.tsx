import { useEffect, useMemo, useReducer, useRef, useState } from "react";
import { ArrowRight, Check, ChevronLeft, Network, Pause, Play, RotateCcw, TriangleAlert } from "lucide-react";
import { navigate } from "../../app/router";
import { setupCanvas, useSize } from "../../ui/canvas";
import { Slider, formatNumber } from "../../ui/controls";
import { useCompact } from "../../ui/responsive";
import { STAGES, type Stage } from "./stages";
import { error, forward, initParams, newTrainer, plateaued, trainStep, type Params, type Trainer } from "./tinynet";
import "./basics.css";

/*
 * From one neuron to a network: a path of small problems. Each stage tries a network,
 * shows where it succeeds or gets stuck, and the fix becomes the next stage.
 */

const STORE = "webnn-playground/basics";
/** One color per hidden neuron, shared by the plot and the diagram. */
const NEURON_COLORS = ["#f472b6", "#fbbf24", "#34d399", "#a78bfa", "#22d3ee", "#fb923c", "#facc15", "#60a5fa"];
const MISS = "#fb7185";

type Status = "idle" | "running" | "solved" | "stuck";

interface Run {
  p: Params;
  tr: Trainer;
  errors: number[];
  status: Status;
}

function startRun(stage: Stage): Run {
  const p = initParams(stage.spec, stage.seed ?? 1, stage.init);
  return { p, tr: newTrainer(p), errors: [error(stage.spec, p, stage.data)], status: "idle" };
}

interface Progress {
  at: number;
  seen: string[];
}

function loadProgress(): Progress {
  try {
    const p = JSON.parse(localStorage.getItem(STORE) ?? "") as Progress;
    return { at: Math.min(Math.max(0, p.at | 0), STAGES.length), seen: Array.isArray(p.seen) ? p.seen : [] };
  } catch {
    return { at: 0, seen: [] };
  }
}

export default function Basics() {
  const compact = useCompact();
  const [progress, setProgress] = useState(loadProgress);
  useEffect(() => localStorage.setItem(STORE, JSON.stringify(progress)), [progress]);
  const finished = progress.at >= STAGES.length;
  const stage = STAGES[Math.min(progress.at, STAGES.length - 1)];

  const goTo = (at: number) => setProgress((p) => ({ ...p, at }));
  const markSeen = (id: string) => setProgress((p) => (p.seen.includes(id) ? p : { ...p, seen: [...p.seen, id] }));

  return (
    <div className={`basics ${compact ? "compact" : ""}`}>
      <Stepper at={progress.at} seen={progress.seen} onPick={goTo} />
      {finished ? (
        <Finale onRestart={() => setProgress({ at: 0, seen: [] })} onBack={() => goTo(STAGES.length - 1)} />
      ) : (
        <StageView key={stage.id} stage={stage} index={progress.at} compact={compact} onDone={() => markSeen(stage.id)} onNext={() => goTo(progress.at + 1)} onBack={() => goTo(progress.at - 1)} />
      )}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Path                                                                */
/* ------------------------------------------------------------------ */

function Stepper({ at, seen, onPick }: { at: number; seen: string[]; onPick: (i: number) => void }) {
  const groups: { problem: string; items: { stage: Stage; i: number }[] }[] = [];
  STAGES.forEach((stage, i) => {
    const last = groups.at(-1);
    if (last?.problem === stage.problem) last.items.push({ stage, i });
    else groups.push({ problem: stage.problem, items: [{ stage, i }] });
  });
  const ref = useRef<HTMLElement>(null);
  useEffect(() => {
    ref.current?.querySelector(".step.current")?.scrollIntoView({ block: "nearest", inline: "center" });
  }, [at]);
  return (
    <nav className="panel basics-path" ref={ref} aria-label="Stages">
      <div className="path-title">
        <b>From one neuron</b>
        <span>to a network</span>
      </div>
      {groups.map((g) => (
        <div key={g.problem} className={`path-group ${g.items.some((x) => x.i === at) ? "current" : ""}`}>
          <span className="path-problem">{g.problem}</span>
          <div className="path-steps">
            {g.items.map(({ stage, i }) => {
              const done = seen.includes(stage.id);
              return (
                <button
                  key={stage.id}
                  className={`step ${i === at ? "current" : ""} ${done ? `done ${stage.expect}` : ""}`}
                  onClick={() => onPick(i)}
                  aria-label={`${i + 1}. ${stage.title}`}
                  aria-current={i === at ? "step" : undefined}
                  title={stage.title}
                >
                  {done ? stage.expect === "solve" ? <Check size={11} strokeWidth={3} /> : "✕" : i + 1}
                </button>
              );
            })}
          </div>
        </div>
      ))}
    </nav>
  );
}

/* ------------------------------------------------------------------ */
/* One stage                                                           */
/* ------------------------------------------------------------------ */

function StageView({ stage, index, compact, onDone, onNext, onBack }: { stage: Stage; index: number; compact: boolean; onDone: () => void; onNext: () => void; onBack: () => void }) {
  const run = useRef<Run>(startRun(stage));
  const [, redraw] = useReducer((x: number) => x + 1, 0);
  const r = run.current;

  // Train while running: a few steps a frame until solved or clearly stuck.
  useEffect(() => {
    if (r.status !== "running") return;
    let raf = 0;
    let last = performance.now();
    let budget = 0;
    const loop = (now: number) => {
      const cur = run.current;
      // Time-based: the same pace on 60 Hz, 120 Hz and throttled screens (capped after a stall).
      budget = Math.min(budget + ((now - last) / 1000) * 60 * stage.speed, 15 * stage.speed);
      last = now;
      for (; budget >= 1 && cur.status === "running"; budget -= 1) {
        trainStep(stage.spec, cur.p, cur.tr, stage.data, stage.lr);
        const e = error(stage.spec, cur.p, stage.data);
        cur.errors.push(e);
        if (e < stage.goal) cur.status = "solved";
        else if (!Number.isFinite(e) || plateaued(cur.errors)) cur.status = "stuck";
      }
      redraw();
      if (cur.status === "running") raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [r.status, stage]);

  const outcome = r.status === "solved" || (r.status === "stuck" && stage.expect === "stuck");
  useEffect(() => {
    if (outcome) onDone();
  }, [outcome]); // eslint-disable-line react-hooks/exhaustive-deps

  const learn = () => {
    if (r.status === "running") r.status = "idle";
    else {
      if (r.status === "solved" || r.status === "stuck") run.current = startRun(stage);
      run.current.status = "running";
    }
    redraw();
  };
  const reset = () => {
    run.current = startRun(stage);
    redraw();
  };
  const drag = (key: "w" | "b", v: number) => {
    const p = { ...r.p, [key]: [v] };
    const e = error(stage.spec, p, stage.data);
    run.current = { p, tr: newTrainer(p), errors: [e], status: e < stage.goal && stage.expect === "solve" ? "solved" : "idle" };
    redraw();
  };

  const story = (
    <section className="panel basics-story">
      <div className="story-top">
        <span className="chip story-problem">Problem · {stage.problem}</span>
        <span className="story-count">
          {index + 1} / {STAGES.length}
        </span>
      </div>
      <h2>{stage.title}</h2>
      <p className="story-text">{stage.intro}</p>
      {outcome ? (
        <div className={`story-outcome ${r.status}`}>
          <div className="outcome-head">
            {r.status === "solved" ? <Check size={15} strokeWidth={3} /> : <TriangleAlert size={15} />}
            {r.status === "solved" ? "Solved" : "Stuck"}
          </div>
          <p>{stage.outcome}</p>
          <button className="btn primary" onClick={onNext}>
            {stage.next}
            <ArrowRight size={15} />
          </button>
        </div>
      ) : r.status === "stuck" ? (
        <div className="story-outcome stuck">
          <p>It stopped improving before reaching the dots. Press Learn to start again.</p>
        </div>
      ) : null}
      {index > 0 && !outcome && (
        <button className="btn ghost sm story-back" onClick={onBack}>
          <ChevronLeft size={14} />
          Back
        </button>
      )}
    </section>
  );

  const controls = (
    <div className="basics-controls">
      <div className="controls-row">
        <button className={`btn ${r.status === "running" ? "" : "primary"} learn-btn`} onClick={learn}>
          {r.status === "running" ? <Pause size={15} /> : <Play size={15} fill="currentColor" />}
          {r.status === "running" ? "Pause" : r.status === "solved" || r.status === "stuck" ? "Learn again" : "Learn"}
        </button>
        <button className="icon-btn" onClick={reset} aria-label="Start over" title="Start over">
          <RotateCcw size={15} />
        </button>
        <Mistakes errors={r.errors} goal={stage.goal} status={r.status} />
      </div>
      {stage.sliders && (
        <div className="controls-sliders">
          {stage.sliders.map((k) => (
            <Slider key={k} label={k === "w" ? "w · weight" : "b · bias"} value={r.p[k][0]} min={k === "w" ? -4 : -3} max={k === "w" ? 4 : 3} step={0.01} onChange={(v) => drag(k, v)} />
          ))}
        </div>
      )}
    </div>
  );

  const plot = (
    <section className="panel basics-plot">
      <Plot stage={stage} p={r.p} />
      {controls}
    </section>
  );

  const net = (
    <section className="panel basics-net">
      <div className="panel-head">
        <div className="panel-title">
          <Network size={14} />
          The network
        </div>
      </div>
      <Diagram stage={stage} p={r.p} />
      <div className="net-formula">{formula(stage, r.p)}</div>
    </section>
  );

  return compact ? (
    <div className="basics-body">
      {story}
      {plot}
      {net}
    </div>
  ) : (
    <div className="basics-body">
      <div className="basics-side">
        {story}
        {net}
      </div>
      {plot}
    </div>
  );
}

function formula(stage: Stage, p: Params): string {
  const { spec } = stage;
  const f = (v: number) => formatNumber(Number(v.toFixed(2)));
  if (!spec.hidden) {
    const wx = `ŷ = ${f(p.w[0])} · x`;
    if (!spec.bias) return wx;
    return `${wx} ${p.b[0] < 0 ? "−" : "+"} ${f(Math.abs(p.b[0]))}`;
  }
  const inner = spec.activation === "relu" ? "ReLU(wᵢ·x + bᵢ)" : "(wᵢ·x + bᵢ)";
  const sum = `Σ vᵢ · ${inner} + c`;
  return spec.output === "sigmoid" ? `ŷ = σ(${sum})` : `ŷ = ${sum}`;
}

/* ------------------------------------------------------------------ */
/* Mistakes meter                                                      */
/* ------------------------------------------------------------------ */

function Mistakes({ errors, goal, status }: { errors: number[]; goal: number; status: Status }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const now = errors[errors.length - 1];
  useEffect(() => {
    const c = ref.current;
    if (!c) return;
    const W = c.clientWidth;
    const H = c.clientHeight;
    const ctx = setupCanvas(c, W, H);
    // Log scale from the goal (bottom) to the worst error so far (top).
    const top = Math.log(Math.max(goal * 4, ...errors));
    const bottom = Math.log(goal / 3);
    const yOf = (e: number) => H - 2 - ((Math.log(Math.max(e, 1e-9)) - bottom) / (top - bottom)) * (H - 4);
    ctx.strokeStyle = "rgba(52, 211, 153, 0.5)";
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(0, yOf(goal));
    ctx.lineTo(W, yOf(goal));
    ctx.stroke();
    ctx.setLineDash([]);
    const n = Math.max(errors.length, 120);
    ctx.strokeStyle = status === "solved" ? "#34d399" : status === "stuck" ? "#fbbf24" : "#a3acbf";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    errors.forEach((e, i) => {
      const x = (i / (n - 1)) * W;
      if (i) ctx.lineTo(x, yOf(e));
      else ctx.moveTo(x, yOf(e));
    });
    ctx.stroke();
  });
  return (
    <div className="mistakes">
      <div className="mistakes-text">
        <span>Mistakes</span>
        <b className={status}>{formatNumber(now)}</b>
        <small>goal &lt; {goal}</small>
      </div>
      <canvas ref={ref} aria-hidden />
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Plot: dots, the network's answer, its mistakes, each neuron's share  */
/* ------------------------------------------------------------------ */

function Plot({ stage, p }: { stage: Stage; p: Params }) {
  const [box, size] = useSize<HTMLDivElement>();
  const ref = useRef<HTMLCanvasElement>(null);
  const range = useMemo(() => {
    if (stage.classify) return { y0: -0.3, y1: 1.3 };
    const ys = stage.data.map((d) => d.y);
    const lo = Math.min(0, ...ys);
    const hi = Math.max(0, ...ys);
    const pad = (hi - lo) * 0.12 + 0.4;
    return { y0: lo - pad, y1: hi + pad };
  }, [stage]);

  useEffect(() => {
    const c = ref.current;
    const { width: W, height: H } = size;
    if (!c || W < 10 || H < 10) return;
    const ctx = setupCanvas(c, W, H);
    const x0 = -3.4;
    const x1 = 3.4;
    const pad = { l: 26, r: 12, t: 12, b: 20 };
    const px = (x: number) => pad.l + ((x - x0) / (x1 - x0)) * (W - pad.l - pad.r);
    const py = (y: number) => pad.t + ((range.y1 - y) / (range.y1 - range.y0)) * (H - pad.t - pad.b);
    const { spec } = stage;

    // Grid and axes.
    ctx.font = "10px 'JetBrains Mono Variable', monospace";
    ctx.fillStyle = "#6b7489";
    ctx.lineWidth = 1;
    for (let x = Math.ceil(x0); x <= x1; x += 1) {
      ctx.strokeStyle = x === 0 ? "rgba(148,163,184,0.35)" : "rgba(148,163,184,0.08)";
      ctx.beginPath();
      ctx.moveTo(px(x), pad.t);
      ctx.lineTo(px(x), H - pad.b);
      ctx.stroke();
      ctx.textAlign = "center";
      ctx.fillText(String(x), px(x), H - 6);
    }
    const yStep = range.y1 - range.y0 > 8 ? 2 : stage.classify ? 0.5 : 1;
    for (let y = Math.ceil(range.y0 / yStep) * yStep; y <= range.y1; y += yStep) {
      ctx.strokeStyle = Math.abs(y) < 1e-9 ? "rgba(148,163,184,0.35)" : "rgba(148,163,184,0.08)";
      ctx.beginPath();
      ctx.moveTo(pad.l, py(y));
      ctx.lineTo(W - pad.r, py(y));
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillText(formatNumber(y), pad.l - 5, py(y) + 3);
    }
    ctx.textAlign = "left";
    ctx.fillStyle = "#a3acbf";
    ctx.fillText("x", W - pad.r - 8, py(0) - 5);

    const steps = 240;
    const xs = Array.from({ length: steps + 1 }, (_, i) => x0 + ((x1 - x0) * i) / steps);
    const traces = xs.map((x) => forward(spec, p, x));
    const curve = (ys: number[], color: string, width: number, dash: number[] = []) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.setLineDash(dash);
      ctx.beginPath();
      ys.forEach((y, i) => {
        const cy = Math.max(-H, Math.min(2 * H, py(y)));
        if (i) ctx.lineTo(px(xs[i]), cy);
        else ctx.moveTo(px(xs[i]), cy);
      });
      ctx.stroke();
      ctx.setLineDash([]);
    };

    ctx.save();
    ctx.beginPath();
    ctx.rect(pad.l, pad.t, W - pad.l - pad.r, H - pad.t - pad.b);
    ctx.clip();

    // Each hidden neuron's share of the answer.
    if (spec.hidden && spec.output === "linear") for (let i = 0; i < spec.hidden; i += 1) curve(traces.map((t) => t.parts[i]), NEURON_COLORS[i % NEURON_COLORS.length], 1.4, [5, 4]);

    // Mistakes: from each dot to the answer.
    ctx.strokeStyle = MISS;
    ctx.globalAlpha = 0.65;
    ctx.lineWidth = 1.5;
    for (const d of stage.data) {
      const y = forward(spec, p, d.x).y;
      ctx.beginPath();
      ctx.moveTo(px(d.x), py(d.y));
      ctx.lineTo(px(d.x), py(y));
      ctx.stroke();
    }
    ctx.globalAlpha = 1;

    // The network's answer.
    ctx.shadowColor = "rgba(139,123,255,0.8)";
    ctx.shadowBlur = 10;
    curve(traces.map((t) => t.y), "#a99dff", 2.6);
    ctx.shadowBlur = 0;

    // The examples.
    for (const d of stage.data) {
      ctx.fillStyle = stage.classify ? (d.y > 0.5 ? "#38bdf8" : "#f59e0b") : "#e6e9f2";
      ctx.beginPath();
      ctx.arc(px(d.x), py(d.y), 3.6, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.restore();

    if (stage.classify) {
      ctx.fillStyle = "#6b7489";
      ctx.textAlign = "left";
      ctx.fillText("yes", pad.l + 4, py(1) - 6);
      ctx.fillText("no", pad.l + 4, py(0) + 14);
    }
  });

  return (
    <div className="plot-area" ref={box}>
      <canvas ref={ref} />
      <div className="plot-legend">
        <span>
          <i className="lg-dot" />
          examples
        </span>
        <span>
          <i className="lg-line" />
          network’s answer
        </span>
        <span>
          <i className="lg-miss" />
          mistakes
        </span>
        {stage.spec.hidden > 0 && stage.spec.output === "linear" && (
          <span>
            <i className="lg-share" />
            each neuron’s share
          </span>
        )}
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Network diagram                                                     */
/* ------------------------------------------------------------------ */

function edgeStyle(w: number) {
  return { stroke: w >= 0 ? "#38bdf8" : "#f59e0b", strokeWidth: 1 + Math.min(4, Math.abs(w) * 1.3), opacity: 0.35 + Math.min(0.6, Math.abs(w) * 0.3) };
}

function Glyph({ x, y, kind }: { x: number; y: number; kind: "relu" | "linear" }) {
  const d = kind === "relu" ? `M${x - 7} ${y + 4} L${x} ${y + 4} L${x + 7} ${y - 5}` : `M${x - 7} ${y + 5} L${x + 7} ${y - 5}`;
  return <path d={d} fill="none" stroke="currentColor" strokeWidth={1.6} strokeLinecap="round" strokeLinejoin="round" />;
}

function Diagram({ stage, p }: { stage: Stage; p: Params }) {
  const { spec } = stage;
  const n = spec.hidden;
  const labels = n <= 2;
  // Room above and below for the bias labels when they are shown.
  const margin = labels && spec.bias ? 42 : 22;
  const H = n ? Math.max(120, (n - 1) * 30 + 2 * margin) : 120;
  const mid = H / 2;
  const X = { in: 34, hid: 160, out: 286 };
  const hy = (i: number) => (n === 1 ? mid : margin + (i * (H - 2 * margin)) / (n - 1));
  const f = (v: number) => formatNumber(Number(v.toFixed(2)));
  const out = spec.output === "sigmoid" ? "σ" : "ŷ";

  return (
    <svg className="net-diagram" viewBox={`0 0 320 ${H}`} role="img" aria-label="Network diagram">
      {!n ? (
        <>
          <line x1={X.in} y1={mid} x2={X.out} y2={mid} {...edgeStyle(p.w[0])} />
          <text x={(X.in + X.out) / 2} y={mid - 10} className="w-label">
            w = {f(p.w[0])}
          </text>
        </>
      ) : (
        Array.from({ length: n }, (_, i) => (
          <g key={i}>
            <line x1={X.in} y1={mid} x2={X.hid} y2={hy(i)} {...edgeStyle(p.w[i])} />
            <line x1={X.hid} y1={hy(i)} x2={X.out} y2={mid} {...edgeStyle(p.v[i])} />
            {labels && (
              <>
                <text x={(X.in + X.hid) / 2} y={(mid + hy(i)) / 2 + (hy(i) < mid ? -8 : 16)} className="w-label">
                  w{n > 1 ? sub(i) : ""} {f(p.w[i])}
                </text>
                <text x={(X.hid + X.out) / 2} y={(mid + hy(i)) / 2 + (hy(i) < mid ? -8 : 16)} className="w-label">
                  v{n > 1 ? sub(i) : ""} {f(p.v[i])}
                </text>
              </>
            )}
          </g>
        ))
      )}
      <circle cx={X.in} cy={mid} r={15} className="node in" />
      <text x={X.in} y={mid + 4} className="node-label">
        x
      </text>
      {Array.from({ length: n }, (_, i) => {
        const color = NEURON_COLORS[i % NEURON_COLORS.length];
        const r = labels ? 15 : 11;
        return (
          <g key={i} style={{ color }}>
            <circle cx={X.hid} cy={hy(i)} r={r} className="node hid" stroke={color} />
            <Glyph x={X.hid} y={hy(i)} kind={spec.activation} />
            {labels && spec.bias && (
              <text x={X.hid} y={hy(i) + (hy(i) < mid ? -22 : 30)} className="b-label">
                b{n > 1 ? sub(i) : ""} {f(p.b[i])}
              </text>
            )}
          </g>
        );
      })}
      <circle cx={X.out} cy={mid} r={15} className="node out" />
      <text x={X.out} y={mid + 4} className="node-label">
        {out}
      </text>
      {!n && spec.bias && (
        <text x={X.out} y={mid + 34} className="b-label">
          + b = {f(p.b[0])}
        </text>
      )}
    </svg>
  );
}

const sub = (i: number) => "₁₂₃₄₅₆₇₈₉"[i] ?? String(i + 1);

/* ------------------------------------------------------------------ */
/* The end of the path                                                 */
/* ------------------------------------------------------------------ */

function Finale({ onRestart, onBack }: { onRestart: () => void; onBack: () => void }) {
  const learned = [
    ["Weight", "how strongly an input counts"],
    ["Bias", "shifts the answer up or down"],
    ["Learning", "nudge every weight to shrink the mistakes"],
    ["Activation", "a bend, so neurons can make curves"],
    ["Width", "more neurons, more bends"],
    ["Sigmoid", "turns the answer into a probability"],
  ];
  return (
    <div className="basics-body finale">
      <section className="panel basics-story finale-card">
        <h2>You built a network</h2>
        <p className="story-text">Every network — up to the ones that write text — is made of these pieces:</p>
        <ul className="learned">
          {learned.map(([k, v]) => (
            <li key={k}>
              <Check size={14} strokeWidth={3} />
              <b>{k}</b>
              <span>{v}</span>
            </li>
          ))}
        </ul>
        <p className="story-text">The Neural Lab uses them with two inputs and as many layers as you like, so you can watch a network split a plane into colors.</p>
        <div className="finale-actions">
          <button className="btn primary" onClick={() => navigate("lab")}>
            Open the Neural Lab
            <ArrowRight size={15} />
          </button>
          <button className="btn ghost" onClick={onBack}>
            <ChevronLeft size={14} />
            Back
          </button>
          <button className="btn ghost" onClick={onRestart}>
            <RotateCcw size={14} />
            Start over
          </button>
        </div>
      </section>
    </div>
  );
}
