import { useEffect, useMemo, useReducer, useRef, useState } from "react";
import { ArrowRight, Check, Eye, Network, Pause, Play, Plus, RotateCcw, StepForward, TriangleAlert } from "lucide-react";
import { setupCanvas, useSize } from "../../ui/canvas";
import { formatNumber } from "../../ui/controls";
import { beginLesson, nextLesson, type LessonDescriptor } from "../../learn/lessons";
import { useLearn } from "../../learn/store";
import { STAGES, findAnswer, knobs, type Stage } from "./stages";
import { addNeuron, descentStep, error, fitNeuron, forward, gradients, initParams, newTrainer, plateaued, sigmoid, trainStep, type Params, type Trainer } from "./tinynet";

/*
 * A hands-on lesson: a few stages, each trying a network on a problem. You drag its weights
 * until the line fits the dots (it turns green; let go to solve it), or reveal the answer. Some
 * networks can't fit at all, and the stage says why; the fix is the next stage. The network is
 * always in view, computing the answer for an x you point at.
 */

/** One color per hidden neuron, shared by the plot and the diagram. */
const NEURON_COLORS = ["#f472b6", "#fbbf24", "#34d399", "#a78bfa", "#22d3ee", "#fb923c", "#facc15", "#60a5fa"];
const MISS = "#fb7185";
const ANSWER = "#a99dff";

const GOOD = "#34d399";

type Status = "idle" | "revealing" | "running" | "solved" | "stuck";

interface Run {
  p: Params;
  tr: Trainer;
  errors: number[];
  status: Status;
  /** Who found it: you (dragging, stepping, building) or the revealed answer. */
  by?: "you" | "reveal";
  /** Where a reveal glides the bars to. */
  target?: Params;
  /** A word about what just happened, shown until you move on. */
  note?: string;
}

function startRun(stage: Stage): Run {
  const p = initParams(stage.spec, stage.seed ?? 1, stage.init);
  return { p, tr: newTrainer(p), errors: [error(stage.spec, p, stage.data)], status: "idle" };
}

const clone = (p: Params): Params => ({ w: [...p.w], b: [...p.b], v: [...p.v], c: p.c });
const mix = (from: Params, to: Params, k: number): Params => {
  const m = (a: number, b: number) => a + (b - a) * k;
  return { w: from.w.map((v, i) => m(v, to.w[i])), b: from.b.map((v, i) => m(v, to.b[i])), v: from.v.map((v, i) => m(v, to.v[i])), c: m(from.c, to.c) };
};
const ease = (t: number) => (t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2);
const last = (a: number[]) => a[a.length - 1];
/** How long the answer takes to show: long enough to follow, short enough not to wait for. */
const GLIDE_MS = 1100;
/** Without bars to watch, Auto finishes within a few seconds. */
const LEARN_SECONDS = 3;
/** With bars to watch, Auto takes steps slowly enough to follow each one. */
const STEPS_PER_SECOND = 8;

/** The stage as it stands: a network you build has as many neurons as you've added. */
const withNeurons = (stage: Stage, n: number): Stage =>
  stage.mode === "build" && n !== stage.spec.hidden ? { ...stage, spec: { ...stage.spec, hidden: n } } : stage;

/** How many numbers the network has to learn. */
function weightCount(stage: Stage): number {
  const { hidden, bias, sumOut, keepC } = stage.spec;
  if (!hidden) return bias ? 2 : 1;
  return hidden * (bias ? 2 : 1) + (sumOut ? 0 : hidden) + (bias && !sumOut && !keepC ? 1 : 0);
}

interface NextMove {
  /** The full label, in the outcome. */
  label: string;
  /** The short one, in place of the main button. */
  short: string;
  go: () => void;
}

/** Plays a hands-on lesson's stages in order, then offers the next lesson. */
export function StageLesson({ lesson, compact }: { lesson: LessonDescriptor; compact: boolean }) {
  const stages = useMemo(() => (lesson.stages ?? []).map((id) => STAGES.find((s) => s.id === id)!).filter(Boolean), [lesson]);
  const { stagesSeen, completed, markStage, complete } = useLearn();
  const [at, setAt] = useState(() => Math.max(0, stages.findIndex((s) => !stagesSeen.includes(s.id))));
  const stage = stages[Math.min(at, stages.length - 1)];
  const final = at >= stages.length - 1;
  const following = final ? nextLesson(lesson.id, [...completed, lesson.id]) : null;

  const done = () => {
    markStage(stage.id);
    const seen = new Set([...useLearn.getState().stagesSeen, stage.id]);
    if (stages.every((s) => seen.has(s.id))) complete(lesson.id);
  };

  const next: NextMove | null = final
    ? following
      ? { label: `Next lesson: ${following.label}`, short: "Next lesson", go: () => beginLesson(following.id) }
      : null
    : { label: stage.next, short: "Next step", go: () => setAt(at + 1) };

  return (
    <StageView
      key={stage.id}
      stage={stage}
      compact={compact}
      steps={stages.map((s) => ({ id: s.id, title: s.title, seen: stagesSeen.includes(s.id), expect: s.expect }))}
      at={at}
      onPick={setAt}
      onDone={done}
      next={next}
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
  next: NextMove | null;
}) {
  const run = useRef<Run>(startRun(stage));
  const [, redraw] = useReducer((x: number) => x + 1, 0);
  /** The x fed into the network: where the learner points on the plot. */
  const [probe, setProbe] = useState(1.5);
  /** Bumped on every solve of yours, to replay the celebration. */
  const [party, setParty] = useState(0);
  /** In a network you build: the neuron whose bars you hold. */
  const [chosen, setChosen] = useState(0);
  /** Dragged since the last let-go: a let-go without a drag is not a new solve. */
  const moved = useRef(false);
  const mode = stage.mode ?? "drag";
  // Building has no single answer to reveal; working it out would only hold up the page.
  const answer = useMemo(() => (mode === "build" ? null : findAnswer(stage)), [stage, mode]);
  const r = run.current;
  const n = r.p.w.length;
  const live = withNeurons(stage, n);
  const bars = knobs(stage, chosen);
  const err = last(r.errors);
  const fits = err < stage.goal;
  const outcome = r.status === "solved" || r.status === "stuck";
  const busy = r.status === "revealing" || r.status === "running";
  /** Where nothing fits: close enough to the best there is. */
  const nearBest = (e: number) => !!answer && stage.expect === "stuck" && e <= last(answer.errors) * 1.08 + 0.02;

  // The arrows: which way each bar should go to make the mistakes smaller, scaled to the start.
  const showArrows = mode === "arrows" || (mode === "step" && bars.length > 0);
  const grads = showArrows ? gradients(live.spec, r.p, stage.data) : null;
  const gradScale = useMemo(() => {
    const g = gradients(stage.spec, startRun(stage).p, stage.data);
    return Math.max(1e-6, ...knobs(stage).map((k) => Math.abs(g[k.key][k.i])));
  }, [stage]);

  const celebrate = (cur: Run) => {
    cur.status = "solved";
    cur.by = "you";
    cur.note = undefined;
    setParty((k) => k + 1);
  };

  const stepOnce = (cur: Run) => {
    const spec = withNeurons(stage, cur.p.w.length).spec;
    if (bars.length) descentStep(spec, cur.p, stage.data, stage.lr);
    else trainStep(spec, cur.p, cur.tr, stage.data, stage.lr);
    cur.p = { ...cur.p };
    cur.errors.push(error(spec, cur.p, stage.data));
  };

  // Glide the bars to a revealed answer, or step downhill on Auto.
  useEffect(() => {
    const cur = run.current;
    if (cur.status !== "revealing" && cur.status !== "running") return;
    const spec = withNeurons(stage, cur.p.w.length).spec;
    let raf = 0;
    if (cur.status === "revealing") {
      const from = clone(cur.p);
      const to = cur.target ?? from;
      const t0 = performance.now();
      const loop = (now: number) => {
        if (cur.status !== "revealing") return;
        const k = ease(Math.min(1, (now - t0) / GLIDE_MS));
        cur.p = mix(from, to, k);
        const e = error(spec, cur.p, stage.data);
        cur.errors.push(e);
        if (k >= 1) {
          if (mode === "build") {
            if (e < stage.goal) celebrate(cur);
            else {
              cur.status = "idle";
              cur.note =
                cur.p.w.length < (stage.maxNeurons ?? 8)
                  ? `Neuron ${chosen + 1} is bent in its best place. Add another neuron for the next turn.`
                  : `Neuron ${chosen + 1} is bent in its best place. Touch up the others too.`;
            }
          } else {
            cur.status = e < stage.goal ? "solved" : "stuck";
            cur.by = "reveal";
          }
        }
        redraw();
        if (cur.status === "revealing") raf = requestAnimationFrame(loop);
      };
      raf = requestAnimationFrame(loop);
    } else {
      const perSecond = bars.length ? STEPS_PER_SECOND : Math.max(60 * stage.speed, (answer?.errors.length ?? 600) / LEARN_SECONDS);
      let prev = performance.now();
      let budget = 1;
      const loop = (now: number) => {
        if (cur.status !== "running") return;
        budget = Math.min(budget + ((now - prev) / 1000) * perSecond, Math.max(1, perSecond / 4));
        prev = now;
        for (; budget >= 1 && cur.status === "running"; budget -= 1) {
          stepOnce(cur);
          const e = last(cur.errors);
          if (e < stage.goal) celebrate(cur);
          else if (!Number.isFinite(e) || plateaued(cur.errors)) cur.status = "idle";
        }
        redraw();
        if (cur.status === "running") raf = requestAnimationFrame(loop);
      };
      raf = requestAnimationFrame(loop);
    }
    return () => cancelAnimationFrame(raf);
  }, [r.status, stage]); // eslint-disable-line react-hooks/exhaustive-deps

  const outcomeRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!outcome) return;
    onDone();
    // On a phone the outcome sits above the plot: bring it into view once the celebration is over.
    if (!compact) return;
    const t = setTimeout(() => outcomeRef.current?.scrollIntoView({ block: "nearest", behavior: "smooth" }), r.by === "you" ? 1400 : 400);
    return () => clearTimeout(t);
  }, [outcome]); // eslint-disable-line react-hooks/exhaustive-deps

  const glideTo = (target: Params) => {
    moved.current = false;
    run.current.target = target;
    run.current.status = "revealing";
    run.current.note = undefined;
    redraw();
  };
  const reveal = () => answer && glideTo(answer.p);
  const revealNeuron = () => glideTo(fitNeuron(live.spec, r.p, stage.data, chosen));
  const step = () => {
    const cur = run.current;
    if (cur.status === "running") cur.status = "idle";
    stepOnce(cur);
    if (last(cur.errors) < stage.goal) celebrate(cur);
    redraw();
  };
  const auto = () => {
    const cur = run.current;
    cur.status = cur.status === "running" ? "idle" : "running";
    redraw();
  };
  const addOne = () => {
    const cur = run.current;
    cur.p = addNeuron(cur.p, 1, 0, 0);
    cur.errors.push(error(withNeurons(stage, n + 1).spec, cur.p, stage.data));
    cur.note = `Neuron ${n + 1} added, bent at 0 but adding nothing yet: drag its v to give it a say.`;
    setChosen(n);
    redraw();
  };
  const reset = () => {
    moved.current = false;
    run.current = startRun(stage);
    setChosen(0);
    redraw();
  };
  const drag = (key: "w" | "b" | "v", i: number, v: number) => {
    const cur = run.current;
    cur.p = { ...cur.p, [key]: cur.p[key].map((x, j) => (j === i ? v : x)) };
    cur.errors.push(error(live.spec, cur.p, stage.data));
    if (cur.errors.length > 600) cur.errors.splice(0, cur.errors.length - 600);
    if (cur.status === "revealing" || cur.status === "running") cur.status = "idle";
    cur.note = undefined;
    moved.current = true;
    redraw();
  };
  /** Letting go of a bar while the line is green solves it; where nothing fits, getting as close as it gets ends it. */
  const release = () => {
    const cur = run.current;
    const wasMoved = moved.current;
    moved.current = false;
    if (wasMoved && cur.status !== "revealing" && cur.status !== "running") {
      const e = last(cur.errors);
      if (e < stage.goal) celebrate(cur);
      else if (nearBest(e) && cur.status !== "stuck") {
        cur.status = "stuck";
        cur.by = "you";
      }
    }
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
      {outcome && (
        <div className={`story-outcome ${r.status}`} ref={outcomeRef}>
          <div className="outcome-head">
            {r.status === "solved" ? <Check size={15} strokeWidth={3} /> : <TriangleAlert size={15} />}
            {r.status === "stuck" ? (r.by === "you" ? "As close as it gets" : "No answer fits") : r.by === "you" ? "Solved!" : "The answer"}
          </div>
          <p>{stage.outcome}</p>
          {next && (
            <button className="btn primary" onClick={next.go}>
              {next.label}
              <ArrowRight size={15} />
            </button>
          )}
        </div>
      )}
    </section>
  );

  const bar = bars.length === 1 ? "the bar" : "the bars";
  const count = weightCount(live);
  const hint =
    r.status === "revealing"
      ? mode === "build"
        ? `Finding the best place for neuron ${chosen + 1}…`
        : "Moving the bars to the answer…"
      : r.status === "running"
        ? bars.length
          ? "Stepping downhill…"
          : `Following ${count} arrows at once…`
        : r.status === "stuck"
          ? r.by === "you"
            ? (stage.closest ?? "As close as it gets.")
            : "Even the best weights miss the dots."
          : fits && moved.current
            ? "That fits — let go!"
            : r.status === "solved"
              ? r.by === "reveal"
                ? `That’s the answer. Move ${bar} to see how it changes.`
                : mode === "step" && !bars.length
                  ? `Solved in ${r.errors.length - 1} steps.`
                  : "Solved!"
              : (r.note ??
                (mode === "step"
                  ? bars.length
                    ? "One step moves every bar a little along its arrow."
                    : `${count} weights, ${count} arrows — press Auto to follow them all.`
                  : mode === "arrows"
                    ? "Drag each bar the way its arrow points. The line turns green when it fits."
                    : mode === "build"
                      ? n === 1
                        ? "One neuron, one bend. Add a neuron for every turn of the wave."
                        : `Neuron ${chosen + 1}: b moves its bend, w tilts it, v sets how much it adds.`
                      : stage.expect === "solve"
                        ? `Drag ${bar} until the line runs through the dots. It turns green when it fits.`
                        : `Drag ${bar} to fit the dots.`));

  const names = bars.length > 2 || mode === "build";
  const label = (key: "w" | "b" | "v", i: number) =>
    mode === "build"
      ? `${key}${sub(i)} · ${key === "w" ? "tilt" : key === "b" ? "bend" : "how much"}`
      : names
        ? `${key}${sub(i)}`
        : key === "w"
          ? "w · weight"
          : "b · bias";

  const main = mode === "step" ? (
    <>
      <button className="btn" onClick={step}>
        <StepForward size={15} />
        One step
      </button>
      <button className={`btn ${r.status === "running" ? "" : "primary"} auto-btn`} onClick={auto}>
        {r.status === "running" ? <Pause size={15} /> : <Play size={15} fill="currentColor" />}
        {r.status === "running" ? "Pause" : "Auto"}
      </button>
    </>
  ) : mode === "build" ? (
    <button className="btn primary reveal-btn" onClick={revealNeuron} disabled={busy}>
      <Eye size={15} />
      Reveal neuron {chosen + 1}
    </button>
  ) : (
    <button className="btn primary reveal-btn" onClick={reveal} disabled={busy}>
      <Eye size={15} />
      Reveal answer
    </button>
  );

  const controls = (
    <div className={`fit-panel ${fits ? "fits" : ""}`}>
      <p className="fit-hint" aria-live="polite">
        {hint}
      </p>
      {mode === "build" && (
        <div className="neuron-chips" role="group" aria-label="Neurons">
          {r.p.w.map((_, i) => (
            <button
              key={i}
              className={`neuron-chip ${i === chosen ? "on" : ""}`}
              style={{ "--c": NEURON_COLORS[i % NEURON_COLORS.length] } as React.CSSProperties}
              onClick={() => setChosen(i)}
              aria-label={`Neuron ${i + 1}`}
              aria-pressed={i === chosen}
            >
              {i + 1}
            </button>
          ))}
          {n < (stage.maxNeurons ?? 8) && (
            <button className="btn add-neuron" onClick={addOne}>
              <Plus size={14} />
              Add a neuron
            </button>
          )}
        </div>
      )}
      {bars.length > 0 && (
        <div className={`fit-bars ${mode === "build" ? "three" : bars.length > 2 ? "many" : ""}`}>
          {bars.map(({ key, i }) => {
            const g = grads?.[key][i];
            return (
              <FitBar
                key={`${key}${i}`}
                label={label(key, i)}
                color={names ? NEURON_COLORS[i % NEURON_COLORS.length] : undefined}
                value={r.p[key][i]}
                fits={fits}
                arrow={g === undefined || fits ? undefined : Math.max(-1, Math.min(1, -g / gradScale))}
                onChange={(v) => drag(key, i, v)}
                onRelease={release}
              />
            );
          })}
        </div>
      )}
      <div className="controls-row">
        {outcome && next ? (
          <button className="btn primary next-btn" onClick={next.go} title={next.label}>
            {next.short}
            <ArrowRight size={15} />
          </button>
        ) : (
          main
        )}
        <button className="icon-btn" onClick={reset} aria-label="Start over" title="Start over">
          <RotateCcw size={15} />
        </button>
        <Mistakes errors={r.errors} goal={stage.goal} fits={fits} />
      </div>
    </div>
  );

  return (
    <div className="lesson-stage">
      {story}
      <section className={`panel lesson-main ${mode === "build" ? "build" : n > 2 ? "big-net" : ""}`}>
        <Plot stage={live} p={r.p} probe={probe} onProbe={setProbe} compact={compact} fits={fits} party={party} chosen={mode === "build" ? chosen : undefined} />
        {controls}
        <div className="lesson-net">
          <div className="net-head">
            <Network size={14} />
            <b>The network</b>
            <span>
              computing ŷ for x = <span className="math">{formatNumber(Number(probe.toFixed(2)))}</span>
            </span>
          </div>
          <Diagram stage={live} p={r.p} x={probe} chosen={mode === "build" ? chosen : undefined} onChoose={mode === "build" ? setChosen : undefined} />
          <Working stage={live} p={r.p} x={probe} />
        </div>
      </section>
    </div>
  );
}

/** One weight to drag. Letting go is what counts, so the bar reports it. */
function FitBar({
  label,
  color,
  value,
  fits,
  arrow,
  onChange,
  onRelease,
}: {
  label: string;
  color?: string;
  value: number;
  fits: boolean;
  /** Which way to go to make the mistakes smaller, −1…1: its sign is the direction, its size how much it matters. */
  arrow?: number;
  onChange: (v: number) => void;
  onRelease: () => void;
}) {
  const pos = Math.max(0, Math.min(1, (value - BAR.min) / (BAR.max - BAR.min)));
  const len = arrow === undefined ? 0 : Math.abs(arrow);
  // The native change event fires once the bar is let go, after any last input: the surest sign of a let-go.
  const input = useRef<HTMLInputElement>(null);
  const released = useRef(onRelease);
  released.current = onRelease;
  useEffect(() => {
    const el = input.current;
    const on = () => released.current();
    el?.addEventListener("change", on);
    return () => el?.removeEventListener("change", on);
  }, []);
  return (
    <label className={`fit-bar ${fits ? "fits" : ""}`}>
      <span className="fit-bar-label">
        {color && <i style={{ background: color }} />}
        {label}
        <b>{fmt(value)}</b>
      </span>
      <span className="fit-track">
        {arrow !== undefined && len > 0.02 && (
          <span
            className={`grad-arrow ${arrow < 0 ? "left" : "right"}`}
            style={{ left: `calc(10px + ${pos} * (100% - 20px))`, width: `${10 + len * 46}px` } as React.CSSProperties}
            aria-hidden
          />
        )}
        <input
          ref={input}
          className="range"
          type="range"
          min={BAR.min}
          max={BAR.max}
          step={BAR.step}
          value={Math.round(value / BAR.step) * BAR.step}
          style={{ "--fill": `${pos * 100}%` } as React.CSSProperties}
          onChange={(e) => onChange(Number(Number(e.target.value).toFixed(2)))}
          onPointerUp={onRelease}
          onTouchEnd={onRelease}
          onKeyUp={onRelease}
          aria-label={label}
        />
      </span>
    </label>
  );
}

const BAR = { min: -3, max: 3, step: 0.05 };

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
  } else if (spec.sumOut) {
    const part = (i: number) => (spec.activation === "relu" ? `ReLU(w${sub(i)}x + b${sub(i)})` : `(w${sub(i)}x + b${sub(i)})`);
    symbolic = `ŷ = ${t.h.map((_, i) => part(i)).join(" + ")}`;
    numbers = `${t.h.map(fmt).join(" + ")} = ${fmt(t.y)}`;
  } else {
    const inner = spec.activation === "relu" ? "ReLU(wᵢ·x + bᵢ)" : "(wᵢ·x + bᵢ)";
    const c = spec.keepC ? "" : " + c";
    symbolic = spec.output === "sigmoid" ? `ŷ = σ(Σ vᵢ · ${inner}${c})` : `ŷ = Σ vᵢ · ${inner}${c}`;
    const sum = t.parts.reduce((a, b) => a + b, 0) + (spec.bias ? p.c : 0);
    const terms = spec.hidden <= 2 ? `${t.h.map((h, i) => `${fmt(p.v[i])}×${fmt(h)}`).join(" + ")}${spec.keepC ? "" : ` ${signed(p.c)}`}` : "";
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

function Mistakes({ errors, goal, fits }: { errors: number[]; goal: number; fits: boolean }) {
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
    ctx.strokeStyle = fits ? GOOD : "#a3acbf";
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
        <b className={fits ? "solved" : ""}>{formatNumber(now)}</b>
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

function Plot({
  stage,
  p,
  probe,
  onProbe,
  compact,
  fits,
  party,
  chosen,
}: {
  stage: Stage;
  p: Params;
  probe: number;
  onProbe: (x: number) => void;
  compact: boolean;
  /** The neuron you hold, drawn bolder than the rest. */
  chosen?: number;
  /** The line fits the dots: draw it green. */
  fits: boolean;
  /** Changes each time you solve it by hand, to celebrate. */
  party: number;
}) {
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
    if (shares)
      for (let i = 0; i < spec.hidden; i += 1) {
        ctx.globalAlpha = chosen === undefined || chosen === i ? 1 : 0.45;
        curve(traces.map((t) => t.parts[i]), NEURON_COLORS[i % NEURON_COLORS.length], chosen === i ? 2.4 : 1.4, [5, 4]);
        ctx.globalAlpha = 1;
      }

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
    ctx.shadowColor = fits ? "rgba(52,211,153,0.85)" : "rgba(139,123,255,0.8)";
    ctx.shadowBlur = fits ? 14 : 10;
    curve(traces.map((t) => t.y), fits ? GOOD : ANSWER, fits ? 3.2 : 2.6);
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
    ctx.strokeStyle = fits ? GOOD : ANSWER;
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
        {party > 0 && <Celebration key={party} />}
      </div>
      <div className="plot-legend">
        <span>
          <i className="lg-dot" />
          examples
        </span>
        <span>
          <i className={`lg-line ${fits ? "fits" : ""}`} />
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
/* Celebration                                                          */
/* ------------------------------------------------------------------ */

const CONFETTI = ["#34d399", "#a3e635", "#fbbf24", "#f472b6", "#38bdf8", "#a99dff"];

/** A burst of confetti and a "Solved!" badge over the plot; it clears itself. */
function Celebration() {
  const [on, setOn] = useState(true);
  const pieces = useMemo(
    () =>
      Array.from({ length: 36 }, (_, i) => {
        const a = (i / 36) * Math.PI * 2 + Math.random() * 0.4;
        const d = 90 + Math.random() * 140;
        return {
          "--dx": `${Math.cos(a) * d}px`,
          "--dy": `${Math.sin(a) * d * 0.7 - 30}px`,
          "--r": `${Math.random() * 720 - 360}deg`,
          "--delay": `${Math.random() * 80}ms`,
          background: CONFETTI[i % CONFETTI.length],
        } as React.CSSProperties;
      }),
    [],
  );
  useEffect(() => {
    const t = setTimeout(() => setOn(false), 1800);
    return () => clearTimeout(t);
  }, []);
  if (!on) return null;
  return (
    <div className="celebration" aria-hidden>
      {pieces.map((style, i) => (
        <i key={i} style={style} />
      ))}
      <div className="celebration-badge">
        <Check size={18} strokeWidth={3} />
        Solved!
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

function Diagram({ stage, p, x, chosen, onChoose }: { stage: Stage; p: Params; x: number; chosen?: number; onChoose?: (i: number) => void }) {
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
                  {!spec.sumOut && (
                    <text x={(X.hid + X.out) / 2} y={(mid + hy(i)) / 2 + (hy(i) < mid ? -8 : 16)} className="w-label">
                      v{n > 1 ? sub(i) : ""} {fmt(p.v[i])}
                    </text>
                  )}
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
          <g
            key={i}
            style={{ color }}
            className={`${on ? "" : "off"} ${onChoose ? "choosable" : ""} ${chosen === i ? "chosen" : ""}`}
            onClick={onChoose && (() => onChoose(i))}
          >
            {chosen === i && <circle cx={X.hid} cy={hy(i)} r={r + 4.5} className="chosen-ring" stroke={color} />}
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
