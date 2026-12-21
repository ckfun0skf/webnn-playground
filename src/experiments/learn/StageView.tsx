import { useEffect, useMemo, useReducer, useRef, useState } from "react";
import { ArrowRight, Check, Network, Pause, Play, RotateCcw, TriangleAlert } from "lucide-react";
import { setupCanvas, useSize } from "../../ui/canvas";
import { Slider, formatNumber } from "../../ui/controls";
import { beginLesson, nextLesson, type LessonDescriptor } from "../../learn/lessons";
import { useLearn } from "../../learn/store";
import { STAGES, type Stage } from "./stages";
import { error, forward, initParams, newTrainer, plateaued, sigmoid, trainStep, type Params, type Trainer } from "./tinynet";

/*
 * A hands-on lesson: a few stages, each trying a network on a problem. A stage either solves
 * it or gets stuck and says why; the fix is the next stage. The network is always in view,
 * computing the answer for an x you point at.
 */

/** One color per hidden neuron, shared by the plot and the diagram. */
const NEURON_COLORS = ["#f472b6", "#fbbf24", "#34d399", "#a78bfa", "#22d3ee", "#fb923c", "#facc15", "#60a5fa"];
const MISS = "#fb7185";
const ANSWER = "#a99dff";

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

/** Plays a hands-on lesson's stages in order, then offers the next lesson. */
export function StageLesson({ lesson, compact }: { lesson: LessonDescriptor; compact: boolean }) {
  const stages = useMemo(() => (lesson.stages ?? []).map((id) => STAGES.find((s) => s.id === id)!).filter(Boolean), [lesson]);
  const { stagesSeen, completed, markStage, complete } = useLearn();
  const [at, setAt] = useState(() => Math.max(0, stages.findIndex((s) => !stagesSeen.includes(s.id))));
  const stage = stages[Math.min(at, stages.length - 1)];
  const last = at >= stages.length - 1;
  const next = last ? nextLesson(lesson.id, [...completed, lesson.id]) : null;

  const done = () => {
    markStage(stage.id);
    const seen = new Set([...useLearn.getState().stagesSeen, stage.id]);
    if (stages.every((s) => seen.has(s.id))) complete(lesson.id);
  };

  return (
    <StageView
      key={stage.id}
      stage={stage}
      compact={compact}
      steps={stages.map((s) => ({ id: s.id, title: s.title, seen: stagesSeen.includes(s.id), expect: s.expect }))}
      at={at}
      onPick={setAt}
      onDone={done}
      next={last ? (next ? { label: `Next lesson: ${next.label}`, go: () => beginLesson(next.id) } : null) : { label: stage.next, go: () => setAt(at + 1) }}
    />
  );
}

interface StepInfo {
  id: string;
  title: string;
  seen: boolean;
  expect: Stage["expect"];
}

function StageView({
  stage,
  compact,
  steps,
  at,
  onPick,
  onDone,
  next,
}: {
  stage: Stage;
  compact: boolean;
  steps: StepInfo[];
  at: number;
  onPick: (i: number) => void;
  onDone: () => void;
  next: { label: string; go: () => void } | null;
}) {
  const run = useRef<Run>(startRun(stage));
  const [, redraw] = useReducer((x: number) => x + 1, 0);
  /** The x fed into the network: where the learner points on the plot. */
  const [probe, setProbe] = useState(1.5);
  const r = run.current;

  // Train while running, at a steady pace whatever the screen's refresh rate.
  useEffect(() => {
    if (r.status !== "running") return;
    let raf = 0;
    let last = performance.now();
    let budget = 0;
    const loop = (now: number) => {
      const cur = run.current;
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
    <section className="panel lesson-story">
      <div className="story-top">
        <span className="chip story-problem">Problem · {stage.problem}</span>
        {steps.length > 1 && (
          <div className="story-steps" aria-label="Steps">
            {steps.map((s, i) => (
              <button
                key={s.id}
                className={`step ${i === at ? "current" : ""} ${s.seen ? `done ${s.expect}` : ""}`}
                onClick={() => onPick(i)}
                aria-label={`Step ${i + 1}: ${s.title}`}
                aria-current={i === at ? "step" : undefined}
                title={s.title}
              >
                {s.seen ? s.expect === "solve" ? <Check size={11} strokeWidth={3} /> : "✕" : i + 1}
              </button>
            ))}
          </div>
        )}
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
          {next && (
            <button className="btn primary" onClick={next.go}>
              {next.label}
              <ArrowRight size={15} />
            </button>
          )}
        </div>
      ) : r.status === "stuck" ? (
        <div className="story-outcome stuck">
          <p>It stopped improving before reaching the dots. Press Learn to start again.</p>
        </div>
      ) : null}
    </section>
  );

  const controls = (
    <div className="lesson-controls">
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

  const main = (
    <section className={`panel lesson-main ${stage.spec.hidden > 2 ? "big-net" : ""}`}>
      <Plot stage={stage} p={r.p} probe={probe} onProbe={setProbe} compact={compact} />
      <div className="lesson-net">
        <div className="net-head">
          <Network size={14} />
          <b>The network</b>
          <span>
            computing ŷ for x = <span className="math">{formatNumber(Number(probe.toFixed(2)))}</span>
          </span>
        </div>
        <Diagram stage={stage} p={r.p} x={probe} />
        <Working stage={stage} p={r.p} x={probe} />
      </div>
      {controls}
    </section>
  );

  return (
    <div className="lesson-stage">
      {story}
      {main}
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* The sum, written out with the numbers for the current x              */
/* ------------------------------------------------------------------ */

const fmt = (v: number) => formatNumber(Number(v.toFixed(2)));
const signed = (v: number) => (v < 0 ? `− ${fmt(-v)}` : `+ ${fmt(v)}`);

function Working({ stage, p, x }: { stage: Stage; p: Params; x: number }) {
  const { spec } = stage;
  const t = forward(spec, p, x);
  let symbolic: string;
  let numbers: string;
  if (!spec.hidden) {
    symbolic = spec.bias ? "ŷ = w · x + b" : "ŷ = w · x";
    numbers = `${fmt(p.w[0])} × ${fmt(x)}${spec.bias ? ` ${signed(p.b[0])}` : ""} = ${fmt(t.y)}`;
  } else {
    const inner = spec.activation === "relu" ? "ReLU(wᵢ·x + bᵢ)" : "(wᵢ·x + bᵢ)";
    symbolic = spec.output === "sigmoid" ? `ŷ = σ(Σ vᵢ · ${inner} + c)` : `ŷ = Σ vᵢ · ${inner} + c`;
    const sum = t.parts.reduce((a, b) => a + b, 0) + (spec.bias ? p.c : 0);
    const terms = spec.hidden <= 2 ? `${t.h.map((h, i) => `${fmt(p.v[i])}×${fmt(h)}`).join(" + ")} ${signed(p.c)}` : "";
    const on = spec.activation === "relu" ? t.h.filter((h) => h > 0).length : spec.hidden;
    if (spec.output === "sigmoid") numbers = `σ(${terms ? `${terms} = ` : ""}${fmt(sum)}) = ${fmt(sigmoid(sum))}`;
    else numbers = terms ? `${terms} = ${fmt(t.y)}` : `ŷ = ${fmt(t.y)}`;
    if (spec.activation === "relu" && spec.hidden > 2) numbers += `  ·  ${on} of ${spec.hidden} neurons on`;
  }
  return (
    <div className="net-working">
      <span>{symbolic}</span>
      <b>{numbers}</b>
    </div>
  );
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
    // Log scale from below the goal (bottom) to the worst error so far (top).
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

const X0 = -3.4;
const X1 = 3.4;
const PAD = { l: 26, r: 12, t: 12, b: 20 };

function Plot({ stage, p, probe, onProbe, compact }: { stage: Stage; p: Params; probe: number; onProbe: (x: number) => void; compact: boolean }) {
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
    const px = (x: number) => PAD.l + ((x - X0) / (X1 - X0)) * (W - PAD.l - PAD.r);
    const py = (y: number) => PAD.t + ((range.y1 - y) / (range.y1 - range.y0)) * (H - PAD.t - PAD.b);
    const { spec } = stage;

    // Grid and axes.
    ctx.font = "10px 'JetBrains Mono Variable', monospace";
    ctx.fillStyle = "#6b7489";
    ctx.lineWidth = 1;
    for (let x = Math.ceil(X0); x <= X1; x += 1) {
      ctx.strokeStyle = x === 0 ? "rgba(148,163,184,0.35)" : "rgba(148,163,184,0.08)";
      ctx.beginPath();
      ctx.moveTo(px(x), PAD.t);
      ctx.lineTo(px(x), H - PAD.b);
      ctx.stroke();
      ctx.textAlign = "center";
      ctx.fillText(String(x), px(x), H - 6);
    }
    const span = range.y1 - range.y0;
    const yStep = stage.classify ? 0.5 : span > 8 ? 2 : 1;
    for (let y = Math.ceil(range.y0 / yStep) * yStep; y <= range.y1; y += yStep) {
      ctx.strokeStyle = Math.abs(y) < 1e-9 ? "rgba(148,163,184,0.35)" : "rgba(148,163,184,0.08)";
      ctx.beginPath();
      ctx.moveTo(PAD.l, py(y));
      ctx.lineTo(W - PAD.r, py(y));
      ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillText(formatNumber(y), PAD.l - 5, py(y) + 3);
    }
    ctx.textAlign = "left";
    ctx.fillStyle = "#a3acbf";
    ctx.fillText("x", W - PAD.r - 8, py(0) - 5);

    const steps = 240;
    const xs = Array.from({ length: steps + 1 }, (_, i) => X0 + ((X1 - X0) * i) / steps);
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
    ctx.rect(PAD.l, PAD.t, W - PAD.l - PAD.r, H - PAD.t - PAD.b);
    ctx.clip();

    const shares = spec.hidden > 0 && spec.output === "linear";
    if (shares) for (let i = 0; i < spec.hidden; i += 1) curve(traces.map((t) => t.parts[i]), NEURON_COLORS[i % NEURON_COLORS.length], 1.4, [5, 4]);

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
    curve(traces.map((t) => t.y), ANSWER, 2.6);
    ctx.shadowBlur = 0;

    // The examples.
    for (const d of stage.data) {
      ctx.fillStyle = stage.classify ? (d.y > 0.5 ? "#38bdf8" : "#f59e0b") : "#e6e9f2";
      ctx.beginPath();
      ctx.arc(px(d.x), py(d.y), 3.6, 0, Math.PI * 2);
      ctx.fill();
    }

    // The x being fed into the network, and what comes out.
    const t = forward(spec, p, probe);
    ctx.strokeStyle = "rgba(230,233,242,0.45)";
    ctx.setLineDash([3, 4]);
    ctx.beginPath();
    ctx.moveTo(px(probe), PAD.t);
    ctx.lineTo(px(probe), H - PAD.b);
    ctx.stroke();
    ctx.setLineDash([]);
    if (shares)
      t.parts.forEach((v, i) => {
        ctx.fillStyle = NEURON_COLORS[i % NEURON_COLORS.length];
        ctx.beginPath();
        ctx.arc(px(probe), py(v), 3.2, 0, Math.PI * 2);
        ctx.fill();
      });
    ctx.fillStyle = "#fff";
    ctx.strokeStyle = ANSWER;
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.arc(px(probe), py(t.y), 5.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.restore();

    if (stage.classify) {
      ctx.fillStyle = "#6b7489";
      ctx.textAlign = "left";
      ctx.fillText("yes", PAD.l + 4, py(1) - 6);
      ctx.fillText("no", PAD.l + 4, py(0) + 14);
    }
  });

  const point = (e: React.PointerEvent<HTMLDivElement>) => {
    if (e.pointerType !== "mouse" && e.buttons === 0 && e.type === "pointermove") return;
    const r = e.currentTarget.getBoundingClientRect();
    const x = X0 + ((e.clientX - r.left - PAD.l) / (r.width - PAD.l - PAD.r)) * (X1 - X0);
    onProbe(Math.max(-3, Math.min(3, Math.round(x * 20) / 20)));
  };

  return (
    <div className="plot-wrap">
      <div className="plot-area" ref={box} onPointerDown={point} onPointerMove={point}>
        <canvas ref={ref} />
      </div>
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
        <span className="plot-hint">{compact ? "Tap" : "Point at"} the plot to feed the network another x</span>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Network diagram, live for one x                                      */
/* ------------------------------------------------------------------ */

function edgeStyle(w: number, live = 1) {
  return { stroke: w >= 0 ? "#38bdf8" : "#f59e0b", strokeWidth: 1 + Math.min(4, Math.abs(w) * 1.3), opacity: (0.3 + Math.min(0.6, Math.abs(w) * 0.3)) * live };
}

function Glyph({ x, y, kind }: { x: number; y: number; kind: "relu" | "linear" }) {
  const d = kind === "relu" ? `M${x - 4} ${y + 2.5} L${x} ${y + 2.5} L${x + 4} ${y - 3}` : `M${x - 4} ${y + 3} L${x + 4} ${y - 3}`;
  return (
    <g>
      <circle cx={x} cy={y} r={7} className="glyph-badge" />
      <path d={d} fill="none" stroke="currentColor" strokeWidth={1.4} strokeLinecap="round" strokeLinejoin="round" />
    </g>
  );
}

function Diagram({ stage, p, x }: { stage: Stage; p: Params; x: number }) {
  const { spec } = stage;
  const n = spec.hidden;
  const labels = n <= 2;
  const t = forward(spec, p, x);
  const margin = labels && spec.bias && n ? 40 : n > 2 ? 32 : 24;
  const H = n ? Math.max(126, (n - 1) * 31 + 2 * margin) : 126;
  const mid = n ? H / 2 : 58;
  const X = { in: 44, hid: 176, out: 308 };
  const hy = (i: number) => (n === 1 ? mid : margin + (i * (H - 2 * margin)) / (n - 1));
  const out = spec.output === "sigmoid" ? "σ" : "ŷ";
  const scale = Math.max(1, ...t.h.map(Math.abs));
  const short = (v: number) => (Math.abs(v) >= 10 ? v.toFixed(0) : v.toFixed(labels ? 2 : 1).replace(/^-0\.0+$/, "0").replace(/^0\.0+$/, "0"));

  return (
    <svg className="net-diagram" viewBox={`0 0 352 ${H}`} role="img" aria-label="Network diagram">
      {!n ? (
        <>
          <line x1={X.in} y1={mid} x2={X.out} y2={mid} {...edgeStyle(p.w[0])} />
          <text x={(X.in + X.out) / 2} y={mid - 10} className="w-label">
            × w = {fmt(p.w[0])}
          </text>
        </>
      ) : (
        Array.from({ length: n }, (_, i) => {
          const on = spec.activation !== "relu" || t.h[i] > 0;
          return (
            <g key={i}>
              <line x1={X.in} y1={mid} x2={X.hid} y2={hy(i)} {...edgeStyle(p.w[i])} />
              <line x1={X.hid} y1={hy(i)} x2={X.out} y2={mid} {...edgeStyle(p.v[i], on ? 1 : 0.25)} />
              {labels && (
                <>
                  <text x={(X.in + X.hid) / 2} y={(mid + hy(i)) / 2 + (hy(i) < mid ? -8 : 16)} className="w-label">
                    w{n > 1 ? sub(i) : ""} {fmt(p.w[i])}
                  </text>
                  <text x={(X.hid + X.out) / 2} y={(mid + hy(i)) / 2 + (hy(i) < mid ? -8 : 16)} className="w-label">
                    v{n > 1 ? sub(i) : ""} {fmt(p.v[i])}
                  </text>
                </>
              )}
            </g>
          );
        })
      )}
      <circle cx={X.in} cy={mid} r={16} className="node in" />
      <text x={X.in} y={mid + 4} className="node-label">
        x
      </text>
      <text x={X.in} y={mid + 32} className="node-value">
        {fmt(x)}
      </text>
      {Array.from({ length: n }, (_, i) => {
        const color = NEURON_COLORS[i % NEURON_COLORS.length];
        const r = labels ? 17 : 13.5;
        const on = spec.activation !== "relu" || t.h[i] > 0;
        return (
          <g key={i} style={{ color }} className={on ? "" : "off"}>
            <circle cx={X.hid} cy={hy(i)} r={r} className="node hid" stroke={color} style={{ fill: color, fillOpacity: 0.08 + 0.5 * Math.min(1, Math.abs(t.h[i]) / scale) }} />
            <text x={X.hid} y={hy(i) + 3.5} className={`hid-value ${labels ? "" : "small"}`}>
              {short(t.h[i])}
            </text>
            {labels && <Glyph x={X.hid + r - 1} y={hy(i) - r + 1} kind={spec.activation} />}
            {labels && spec.bias && (
              <text x={X.hid} y={hy(i) + (hy(i) < mid ? -24 : 32)} className="b-label">
                b{n > 1 ? sub(i) : ""} {fmt(p.b[i])}
              </text>
            )}
          </g>
        );
      })}
      {!labels && n > 0 && spec.activation === "relu" && (
        <text x={X.hid} y={H - 4} className="b-label">
          ReLU
        </text>
      )}
      <circle cx={X.out} cy={mid} r={16} className="node out" />
      <text x={X.out} y={mid + 4} className="node-label">
        {out}
      </text>
      <text x={X.out} y={mid + 32} className="node-value answer">
        {fmt(t.y)}
      </text>
      {!n && spec.bias && (
        <text x={X.out} y={mid - 26} className="b-label">
          + b = {fmt(p.b[0])}
        </text>
      )}
    </svg>
  );
}

const sub = (i: number) => "₁₂₃₄₅₆₇₈₉"[i] ?? String(i + 1);
