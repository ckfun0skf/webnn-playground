import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { ArrowRight, Check, Network, RotateCcw, StepForward, TriangleAlert } from "lucide-react";
import { formatNumber } from "../../ui/controls";
import type { LessonDescriptor } from "../../learn/lessons";
import { useLearn } from "../../learn/store";
import { useLessonNext } from "./next";
import { Celebration } from "./StageView";
import {
  EXAMPLE,
  LEARNING_RATE,
  NUDGE,
  ROUNDS,
  START,
  WEIGHTS,
  afterOf,
  inputOf,
  nudgeEffect,
  pass,
  roundStarts,
  same,
  slopeOf,
  steepest,
  valueOf,
  weightName,
  withValue,
  type Pass,
  type WeightRef,
} from "./backprop";
import type { Params } from "./tinynet";

/*
 * Backpropagation, by hand. First you nudge each weight and watch the error to find which one
 * matters most. Then you walk backward from the error, one multiplication at a time, and get
 * every weight's slope in a single pass. Last, you predict which weight a training step moves
 * most, and learn to read it off the network: (slope of what it feeds) × (what comes in).
 */

const SLOPE = "#fbbf24";
const NEURON = ["#f472b6", "#22d3ee"];
const OUT = "#a99dff";
const fmt = (v: number) => formatNumber(Number((Math.abs(v) < 0.005 ? 0 : v).toFixed(2)));
const signed = (v: number) => (Math.abs(v) < 0.005 ? "0" : `${v > 0 ? "+" : "−"}${fmt(Math.abs(v))}`);
const colorOf = (r: WeightRef) => (r.key === "v" || r.key === "c" ? OUT : NEURON[r.i]);

const STEPS = [
  { id: "bp-nudge", title: "Nudge each weight" },
  { id: "bp-backward", title: "Walk the error backward" },
  { id: "bp-step", title: "Which weight moves most?" },
];

interface Outcome {
  head: string;
  text: ReactNode;
}

export function BackpropLesson({ lesson, compact }: { lesson: LessonDescriptor; compact: boolean }) {
  const { stagesSeen, markStage, complete } = useLearn();
  const [at, setAt] = useState(() => Math.max(0, STEPS.findIndex((s) => !stagesSeen.includes(s.id))));
  const final = at === STEPS.length - 1;
  const lessonNext = useLessonNext(lesson.id);
  const solved = () => {
    markStage(STEPS[at].id);
    const seen = new Set([...useLearn.getState().stagesSeen, STEPS[at].id]);
    if (STEPS.every((s) => seen.has(s.id))) complete(lesson.id);
  };
  const next = final ? lessonNext : { label: `Next: ${STEPS[at + 1].title}`, short: "Next step", go: () => setAt(at + 1) };
  const frame = { steps: STEPS.map((s) => ({ ...s, seen: stagesSeen.includes(s.id) })), at, onPick: setAt, next, compact, onSolved: solved };
  return at === 0 ? <Nudge key="nudge" {...frame} /> : at === 1 ? <Backward key="backward" {...frame} /> : <Rounds key="rounds" {...frame} />;
}

interface FrameProps {
  steps: { id: string; title: string; seen: boolean }[];
  at: number;
  onPick: (i: number) => void;
  next: { label: string; short: string; go: () => void } | null;
  compact: boolean;
  onSolved: () => void;
}

/** The story beside the work, the network, and the controls: the same frame for every step. */
function Frame({
  steps,
  at,
  onPick,
  next,
  compact,
  intro,
  outcome,
  party,
  diagram,
  children,
  hint,
  actions,
  onReset,
}: FrameProps & { intro: ReactNode; outcome: Outcome | null; party: number; diagram: ReactNode; children: ReactNode; hint: ReactNode; actions: ReactNode; onReset: () => void }) {
  const outcomeRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (outcome && compact) outcomeRef.current?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }, [outcome, compact]);
  return (
    <div className="lesson-stage">
      <section className="panel lesson-story">
        <div className="story-top">
          <span className="chip story-problem">One example · x = {EXAMPLE.x}, y = {EXAMPLE.y}</span>
          <div className="story-steps" aria-label="Steps">
            {steps.map((s, i) => (
              <button
                key={s.id}
                className={`step ${i === at ? "current" : ""} ${s.seen ? "done solve" : ""}`}
                onClick={() => onPick(i)}
                aria-label={`Step ${i + 1}: ${s.title}`}
                aria-current={i === at ? "step" : undefined}
                title={s.title}
              >
                {s.seen ? <Check size={11} strokeWidth={3} /> : i + 1}
              </button>
            ))}
          </div>
        </div>
        <h2>{steps[at].title}</h2>
        <div className="story-text">{intro}</div>
        {outcome && (
          <div className="story-outcome solved" ref={outcomeRef}>
            <div className="outcome-head">
              <Check size={15} strokeWidth={3} />
              {outcome.head}
            </div>
            <div className="outcome-text">{outcome.text}</div>
            {next && (
              <button className="btn primary" onClick={next.go}>
                {next.label}
                <ArrowRight size={15} />
              </button>
            )}
          </div>
        )}
      </section>
      <section className="panel lesson-main bp-main">
        {party > 0 && <Celebration key={party} />}
        <div className="net-head">
          <Network size={14} />
          <b>The network</b>
          <span>
            error = (ŷ − y)² · <span style={{ color: SLOPE }}>slope</span> = how much the error changes per unit you push
          </span>
        </div>
        {diagram}
        <div className="fit-panel bp-panel">
          <div className="fit-hint" aria-live="polite">
            {hint}
          </div>
          {children}
          <div className="controls-row">
            {outcome && next ? (
              <button className="btn primary next-btn" onClick={next.go} title={next.label}>
                {next.short}
                <ArrowRight size={15} />
              </button>
            ) : (
              actions
            )}
            <button className="icon-btn" onClick={onReset} aria-label="Start over" title="Start over">
              <RotateCcw size={15} />
            </button>
          </div>
        </div>
      </section>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Step 1: nudge each weight, find the one with the most say           */
/* ------------------------------------------------------------------ */

function Nudge(props: FrameProps) {
  const [effects, setEffects] = useState<Record<string, number>>({});
  const [trying, setTrying] = useState<WeightRef | null>(null);
  const [miss, setMiss] = useState<WeightRef | null>(null);
  const [done, setDone] = useState(false);
  const [party, setParty] = useState(0);
  const timer = useRef(0);
  useEffect(() => () => clearTimeout(timer.current), []);

  const base = pass(START, EXAMPLE.x, EXAMPLE.y);
  const shown = trying ? pass(withValue(START, trying, valueOf(START, trying) + NUDGE), EXAMPLE.x, EXAMPLE.y) : base;
  const tried = WEIGHTS.filter((r) => weightName(r) in effects).length;
  const all = tried === WEIGHTS.length;
  const best = steepest(base.grad);
  const biggest = Math.max(...Object.values(effects).map(Math.abs), 1e-9);

  const nudge = (r: WeightRef) => {
    setEffects((e) => ({ ...e, [weightName(r)]: nudgeEffect(START, r, EXAMPLE.x, EXAMPLE.y) }));
    setTrying(r);
    clearTimeout(timer.current);
    timer.current = window.setTimeout(() => setTrying(null), 1400);
  };
  const tap = (r: WeightRef) => {
    if (done) return nudge(r);
    if (!all) return nudge(r);
    if (same(r, best)) {
      setDone(true);
      setMiss(null);
      setParty((n) => n + 1);
      props.onSolved();
    } else setMiss(r);
  };
  const reset = () => {
    setEffects({});
    setTrying(null);
    setMiss(null);
    setDone(false);
  };

  const off = WEIGHTS.filter((r) => effects[weightName(r)] === 0).map(weightName);
  const hint = trying ? (
    <>
      {weightName(trying)} {fmt(valueOf(START, trying))} → {fmt(valueOf(START, trying) + NUDGE)}: error {fmt(base.error)} → <b>{fmt(shown.error)}</b>
      {shown.error === base.error ? " — no change at all." : shown.error < base.error ? " — better." : " — worse."}
    </>
  ) : done ? (
    <>
      <b>{weightName(best)}</b> has the most say: a nudge changes the error by {signed(effects[weightName(best)])}.
    </>
  ) : all ? (
    miss ? (
      <>
        {weightName(miss)} changed the error by {signed(effects[weightName(miss)])}. Look for the biggest change, up or down.
      </>
    ) : (
      <>
        <b>Which weight has the most say over the error?</b> Tap it.
      </>
    )
  ) : (
    <>
      Tap a weight to push it up by {NUDGE} and watch the error. {tried} of {WEIGHTS.length} tried.
    </>
  );

  return (
    <Frame
      {...props}
      intro={
        <>
          <p>
            The network sees x = {EXAMPLE.x} and answers ŷ = {fmt(base.yhat)}, but the answer is y = {EXAMPLE.y}. Its error is ({fmt(base.yhat)} − {EXAMPLE.y})² = <b>{fmt(base.error)}</b>.
          </p>
          <p>Training has to change the weights to shrink that error. But which weights, and by how much? Find out the plain way: push each weight a little and see what happens.</p>
        </>
      }
      outcome={
        done
          ? {
              head: "Solved!",
              text: (
                <>
                  <p>
                    {weightName(best)} matters most. {off.length > 0 && <>{off.join(", ")} don’t matter at all: neuron 2 is off (z₂ is below 0), so nothing about it reaches ŷ.</>}
                  </p>
                  <p>But it took {WEIGHTS.length} extra runs of the network to learn this for {WEIGHTS.length} weights. A real network has millions of weights.</p>
                </>
              ),
            }
          : null
      }
      party={party}
      diagram={<BpDiagram ps={shown} p={trying ? withValue(START, trying, valueOf(START, trying) + NUDGE) : START} focus={trying ?? (done ? best : miss)} good={done ? best : null} onPick={tap} />}
      hint={hint}
      actions={null}
      onReset={reset}
    >
      <WeightRows
        p={START}
        onTap={tap}
        active={trying}
        good={done ? best : null}
        bad={miss}
        cell={(r) => {
          const e = effects[weightName(r)];
          if (e === undefined) return <span className="bp-tag">Nudge +{NUDGE}</span>;
          return <Bar value={e} max={biggest} label={`error ${signed(e)}`} />;
        }}
      />
    </Frame>
  );
}

/* ------------------------------------------------------------------ */
/* Step 2: backpropagation, one multiplication at a time               */
/* ------------------------------------------------------------------ */

type Group = "y" | "v" | "h" | "z" | "w";

interface Question {
  ask: ReactNode;
  options: string[];
  answer: number;
  /** What answering it works out. */
  work: ReactNode;
  wrong: string;
}

function questions(ps: Pass): Question[] {
  const [h1, h2] = ps.h;
  const [v1, v2] = START.v;
  return [
    {
      ask: (
        <>
          ŷ is {fmt(ps.yhat)}, y is {fmt(ps.y)}. Start at the end: push ŷ up a little. The error…
        </>
      ),
      options: ["goes down", "goes up"],
      answer: ps.dy < 0 ? 0 : 1,
      wrong: `ŷ is below y, so a bigger ŷ is closer to the answer.`,
      work: (
        <>
          ŷ: 2 × (ŷ − y) = 2 × ({fmt(ps.yhat)} − {fmt(ps.y)}) = <b>{fmt(ps.dy)}</b>
        </>
      ),
    },
    {
      ask: (
        <>
          ŷ = v₁·h₁ + v₂·h₂ + c. Push v₁ up by 1, and ŷ goes up by…
        </>
      ),
      options: ["v₁", "h₁", "1"],
      answer: 1,
      wrong: "v₁ multiplies h₁, so each unit of v₁ adds one h₁ to ŷ.",
      work: (
        <>
          v₁: {fmt(ps.dy)} × h₁ ({fmt(h1)}) = <b>{fmt(ps.grad.v[0])}</b> · v₂: {fmt(ps.dy)} × h₂ ({fmt(h2)}) = <b>{fmt(ps.grad.v[1])}</b> · c: {fmt(ps.dy)} × 1 = <b>{fmt(ps.grad.c)}</b>
        </>
      ),
    },
    {
      ask: <>Now one layer further back. Push h₁ up by 1, and ŷ goes up by…</>,
      options: ["x", "h₁", "v₁"],
      answer: 2,
      wrong: "h₁ reaches ŷ through v₁: each unit of h₁ adds v₁.",
      work: (
        <>
          h₁: {fmt(ps.dy)} × v₁ ({fmt(v1)}) = <b>{fmt(ps.dh[0])}</b> · h₂: {fmt(ps.dy)} × v₂ ({fmt(v2)}) = <b>{fmt(ps.dh[1])}</b>
        </>
      ),
    },
    {
      ask: (
        <>
          h = ReLU(z). Neuron 2 is off: z₂ = {fmt(ps.z[1])}, so h₂ = 0. Push z₂ up a little, and h₂…
        </>
      ),
      options: ["goes up as much", "stays 0"],
      answer: 1,
      wrong: "ReLU turns every negative z into 0, and z₂ is still negative.",
      work: (
        <>
          z₁: {fmt(ps.dh[0])} × 1 (on) = <b>{fmt(ps.dz[0])}</b> · z₂: {fmt(ps.dh[1])} × 0 (off) = <b>{fmt(ps.dz[1])}</b>
        </>
      ),
    },
    {
      ask: <>Last layer. z₁ = w₁·x + b₁. Push w₁ up by 1, and z₁ goes up by…</>,
      options: ["1", "x", "w₁"],
      answer: 1,
      wrong: "w₁ multiplies x, so each unit of w₁ adds one x.",
      work: (
        <>
          w₁: {fmt(ps.dz[0])} × x ({fmt(ps.x)}) = <b>{fmt(ps.grad.w[0])}</b> · b₁: {fmt(ps.dz[0])} × 1 = <b>{fmt(ps.grad.b[0])}</b> · w₂, b₂: <b>0</b>
        </>
      ),
    },
  ];
}

/** Which slopes each answered question reveals. */
const REVEALS: Group[] = ["y", "v", "h", "z", "w"];
const groupOf = (r: WeightRef): Group => (r.key === "v" || r.key === "c" ? "v" : "w");

function Backward(props: FrameProps) {
  const ps = useMemo(() => pass(START, EXAMPLE.x, EXAMPLE.y), []);
  const qs = useMemo(() => questions(ps), [ps]);
  const [q, setQ] = useState(0);
  const [wrong, setWrong] = useState<number | null>(null);
  const [party, setParty] = useState(0);
  const done = q >= qs.length;
  const shown = new Set(REVEALS.slice(0, q));

  const answer = (i: number) => {
    if (i !== qs[q].answer) return setWrong(i);
    setWrong(null);
    setQ(q + 1);
    if (q + 1 === qs.length) {
      setParty((n) => n + 1);
      props.onSolved();
    }
  };
  const reset = () => {
    setQ(0);
    setWrong(null);
  };
  const best = steepest(ps.grad);

  return (
    <Frame
      {...props}
      intro={
        <>
          <p>Nudging needs one extra run per weight. Backpropagation gets every slope in one pass, walking backward from the error.</p>
          <p>
            Each step back is one multiplication: <b>slope of a value = slope of what it feeds × how much it moves what it feeds</b>.
          </p>
        </>
      }
      outcome={
        done
          ? {
              head: "Solved!",
              text: (
                <>
                  <p>
                    One backward walk gave all {WEIGHTS.length} slopes, and they match your nudges: a nudge of {NUDGE} changed the error by about slope × {NUDGE}. {weightName(best)} is steepest at {fmt(slopeOf(ps, best))}.
                  </p>
                  <p>That walk is backpropagation. A network with millions of weights still needs only one forward run and one backward walk.</p>
                </>
              ),
            }
          : null
      }
      party={party}
      diagram={<BpDiagram ps={ps} p={START} slopes={shown} good={done ? best : null} />}
      hint={
        done ? (
          <>Every slope, from one walk back. The steepest is {weightName(best)}.</>
        ) : (
          <>
            <span className="bp-step-count">
              Step {q + 1} of {qs.length}
            </span>{" "}
            {qs[q].ask}
          </>
        )
      }
      actions={
        done ? null : (
          <div className="bp-options" role="group" aria-label="Answers">
            {qs[q].options.map((o, i) => (
              <button key={o} className={`btn ${wrong === i ? "bp-wrong" : ""}`} onClick={() => answer(i)}>
                {o}
              </button>
            ))}
          </div>
        )
      }
      onReset={reset}
    >
      {wrong !== null && !done && (
        <p className="bp-feedback">
          <TriangleAlert size={13} />
          {qs[q].wrong}
        </p>
      )}
      {q > 0 && (
        <ol className="bp-log">
          {qs.slice(0, q).map((x, i) => (
            <li key={i}>{x.work}</li>
          ))}
        </ol>
      )}
      <WeightRows
        p={START}
        good={done ? best : null}
        cell={(r) => {
          const nudged = nudgeEffect(START, r, EXAMPLE.x, EXAMPLE.y);
          const known = shown.has(groupOf(r));
          return (
            <span className="bp-slope">
              {known ? (
                <>
                  <span className="muted">
                    {fmt(afterOf(ps, r))} × {fmt(inputOf(ps, r))} =
                  </span>{" "}
                  <b style={{ color: SLOPE }}>{fmt(slopeOf(ps, r))}</b>
                </>
              ) : (
                <span className="muted">slope ?</span>
              )}
              <small>nudge said {signed(nudged)}</small>
            </span>
          );
        }}
      />
    </Frame>
  );
}

/* ------------------------------------------------------------------ */
/* Step 3: predict which weight a training step moves most             */
/* ------------------------------------------------------------------ */

function Rounds(props: FrameProps) {
  const starts = useMemo(roundStarts, []);
  const [k, setK] = useState(0);
  const [guess, setGuess] = useState<WeightRef | null>(null);
  const [stepped, setStepped] = useState(false);
  const [right, setRight] = useState(0);
  const [done, setDone] = useState(false);
  const [party, setParty] = useState(0);

  const round = ROUNDS[k];
  const p = starts[k];
  const ps = pass(p, round.x, round.y);
  const winner = steepest(ps.grad);
  const after = pass(stepFrom(p, ps), round.x, round.y);
  const moves = WEIGHTS.map((r) => -LEARNING_RATE * slopeOf(ps, r));
  const biggest = Math.max(...moves.map(Math.abs), 1e-9);

  const step = () => {
    setStepped(true);
    if (same(guess, winner)) setRight((n) => n + 1);
  };
  const nextRound = () => {
    if (k + 1 < ROUNDS.length) {
      setK(k + 1);
      setGuess(null);
      setStepped(false);
    } else {
      setDone(true);
      setParty((n) => n + 1);
      props.onSolved();
    }
  };
  const reset = () => {
    setK(0);
    setGuess(null);
    setStepped(false);
    setRight(0);
    setDone(false);
  };

  const hint = done ? (
    <>
      You called {right} of {ROUNDS.length}.
    </>
  ) : stepped ? (
    <>
      <b>{same(guess, winner) ? "Right!" : `${weightName(winner)} moved most.`}</b> {round.why} Error on this example: {fmt(ps.error)} → {fmt(after.error)}.
    </>
  ) : guess ? (
    <>
      You picked <b>{weightName(guess)}</b>. Take a step and see.
    </>
  ) : (
    <>
      <span className="bp-step-count">
        Example {k + 1} of {ROUNDS.length}
      </span>{" "}
      x = {fmt(round.x)}, y should be {fmt(round.y)}. <b>Which weight will a step move most?</b> Tap it.
    </>
  );

  return (
    <Frame
      {...props}
      intro={
        <>
          <p>
            A training step moves every weight against its slope: <b>move = −{LEARNING_RATE} × slope</b>. The steepest slope moves most.
          </p>
          <p>
            You can read a slope off the network without the walk: <b>slope = (slope of what it feeds) × (what comes in)</b>. A big input means a big move. An off neuron passes back 0, so none of its weights move.
          </p>
          <p>Three examples, one step each. Before each step, guess.</p>
        </>
      }
      outcome={
        done
          ? {
              head: "Lesson complete",
              text: (
                <>
                  <p>
                    You called {right} of {ROUNDS.length}. Each step, a different weight moved most: the one with a big input and a big slope after it.
                  </p>
                  <p>That’s all backpropagation is: slopes multiplied backward from the error, then each weight moves against its slope. Every network you train here, GPT included, learns this way.</p>
                </>
              ),
            }
          : null
      }
      party={party}
      diagram={<BpDiagram ps={ps} p={p} slopes={stepped || done ? "all" : undefined} focus={guess} good={stepped || done ? winner : null} onPick={stepped || done ? undefined : setGuess} />}
      hint={hint}
      actions={
        stepped ? (
          <button className="btn primary" onClick={nextRound}>
            {k + 1 < ROUNDS.length ? "Next example" : "Finish"}
            <ArrowRight size={15} />
          </button>
        ) : (
          <button className="btn primary" onClick={step} disabled={!guess} title={guess ? undefined : "Pick a weight first"}>
            <StepForward size={15} />
            Take a step
          </button>
        )
      }
      onReset={reset}
    >
      <WeightRows
        p={p}
        onTap={stepped || done ? undefined : setGuess}
        active={guess}
        good={stepped || done ? winner : null}
        cell={(r, i) =>
          stepped || done ? (
            <Bar value={moves[i]} max={biggest} label={`${fmt(valueOf(p, r))} → ${fmt(valueOf(p, r) + moves[i])}`} tone="move" />
          ) : same(r, guess) ? (
            <span className="bp-tag on">your pick</span>
          ) : null
        }
      />
    </Frame>
  );
}

const stepFrom = (p: Params, ps: Pass): Params => ({
  w: p.w.map((v, i) => v - LEARNING_RATE * ps.grad.w[i]),
  b: p.b.map((v, i) => v - LEARNING_RATE * ps.grad.b[i]),
  v: p.v.map((v, i) => v - LEARNING_RATE * ps.grad.v[i]),
  c: p.c - LEARNING_RATE * ps.grad.c,
});

/* ------------------------------------------------------------------ */
/* Pieces                                                              */
/* ------------------------------------------------------------------ */

function WeightRows({
  p,
  cell,
  onTap,
  active,
  good,
  bad,
}: {
  p: Params;
  cell: (r: WeightRef, i: number) => ReactNode;
  onTap?: (r: WeightRef) => void;
  active?: WeightRef | null;
  good?: WeightRef | null;
  bad?: WeightRef | null;
}) {
  return (
    <div className="bp-rows" role={onTap ? "group" : undefined} aria-label="Weights">
      {WEIGHTS.map((r, i) => {
        const cls = `bp-row ${same(r, active) ? "active" : ""} ${same(r, good) ? "good" : ""} ${same(r, bad) ? "bad" : ""}`;
        const body = (
          <>
            <span className="bp-name">
              <i style={{ background: colorOf(r) }} />
              {weightName(r)}
              <b>{fmt(valueOf(p, r))}</b>
            </span>
            <span className="bp-cell">{cell(r, i)}</span>
          </>
        );
        return onTap ? (
          <button key={i} className={cls} onClick={() => onTap(r)}>
            {body}
          </button>
        ) : (
          <div key={i} className={cls}>
            {body}
          </div>
        );
      })}
    </div>
  );
}

/** A signed bar from the middle: left for down, right for up. */
function Bar({ value, max, label, tone }: { value: number; max: number; label: string; tone?: "move" }) {
  const k = Math.min(1, Math.abs(value) / max);
  const zero = Math.abs(value) < 0.005;
  return (
    <span className={`bp-bar ${tone ?? (zero ? "zero" : value < 0 ? "down" : "up")}`}>
      <span className="bp-bar-track">
        {!zero && <span className="bp-bar-fill" style={{ width: `${k * 50}%`, [value < 0 ? "right" : "left"]: "50%" } as React.CSSProperties} />}
      </span>
      <span className="bp-bar-label">{label}</span>
    </span>
  );
}

/** x → two neurons → ŷ → error, with every value, and the slopes found so far in amber. */
function BpDiagram({
  ps,
  p,
  slopes,
  focus,
  good,
  onPick,
}: {
  ps: Pass;
  p: Params;
  slopes?: Set<Group> | "all";
  focus?: WeightRef | null;
  good?: WeightRef | null;
  onPick?: (r: WeightRef) => void;
}) {
  const has = (g: Group) => slopes === "all" || !!slopes?.has(g);
  const X = { x: 56, y: 140 };
  const N = [
    { x: 270, y: 70 },
    { x: 270, y: 210 },
  ];
  const Y = { x: 452, y: 140 };
  const E = { x: 556, y: 140 };
  const along = (a: { x: number; y: number }, b: { x: number; y: number }, t: number) => ({ x: a.x + (b.x - a.x) * t, y: a.y + (b.y - a.y) * t });

  const chip = (r: WeightRef, at: { x: number; y: number }) => {
    const slope = has(groupOf(r)) ? slopeOf(ps, r) : null;
    const h = slope === null ? 22 : 36;
    const cls = `bp-chip ${same(r, focus) ? "focus" : ""} ${same(r, good) ? "good" : ""} ${onPick ? "pickable" : ""}`;
    return (
      <g
        key={weightName(r)}
        className={cls}
        transform={`translate(${at.x} ${at.y})`}
        onClick={onPick ? () => onPick(r) : undefined}
        role={onPick ? "button" : undefined}
        aria-label={onPick ? `${weightName(r)} = ${fmt(valueOf(p, r))}` : undefined}
        tabIndex={onPick ? 0 : undefined}
        onKeyDown={onPick ? (e) => (e.key === "Enter" || e.key === " ") && onPick(r) : undefined}
      >
        <rect x={-34} y={-11} width={68} height={h} rx={7} style={{ stroke: colorOf(r) }} />
        <text className="bp-chip-text" y={4}>
          {weightName(r)} {fmt(valueOf(p, r))}
        </text>
        {slope !== null && (
          <text className="bp-chip-slope" y={19}>
            {fmt(slope)}
          </text>
        )}
      </g>
    );
  };

  const nodeSlope = (text: string, at: { x: number; y: number }) => (
    <text className="bp-node-slope" x={at.x} y={at.y}>
      {text}
    </text>
  );

  return (
    <svg className="bp-diagram" viewBox="0 0 600 280" role="img" aria-label={`x = ${fmt(ps.x)}, ŷ = ${fmt(ps.yhat)}, error = ${fmt(ps.error)}`}>
      {N.map((n, i) => (
        <line key={`a${i}`} className="bp-edge" x1={X.x} y1={X.y} x2={n.x} y2={n.y} style={{ opacity: ps.z[i] > 0 ? 1 : 0.35 }} />
      ))}
      {N.map((n, i) => (
        <line key={`b${i}`} className="bp-edge" x1={n.x} y1={n.y} x2={Y.x} y2={Y.y} style={{ opacity: ps.z[i] > 0 ? 1 : 0.35 }} />
      ))}
      <line className="bp-edge" x1={Y.x} y1={Y.y} x2={E.x - 34} y2={E.y} />

      <circle className="bp-node in" cx={X.x} cy={X.y} r={24} />
      <text className="bp-node-name" x={X.x} y={X.y - 4}>
        x
      </text>
      <text className="bp-node-value" x={X.x} y={X.y + 11}>
        {fmt(ps.x)}
      </text>

      {N.map((n, i) => {
        const on = ps.z[i] > 0;
        return (
          <g key={`n${i}`} className={on ? "" : "off"}>
            <circle className="bp-node hid" cx={n.x} cy={n.y} r={27} style={{ stroke: NEURON[i] }} />
            <text className="bp-node-small" x={n.x} y={n.y - 8}>
              z {fmt(ps.z[i])}
            </text>
            <text className="bp-node-value" x={n.x} y={n.y + 8}>
              h {fmt(ps.h[i])}
            </text>
            <text className="bp-node-small" x={n.x} y={n.y + 19}>
              {on ? "on" : "off"}
            </text>
            {(has("h") || has("z")) &&
              nodeSlope(
                [has("h") ? `h ${fmt(ps.dh[i])}` : "", has("z") ? `z ${fmt(ps.dz[i])}` : ""].filter(Boolean).join(" · "),
                { x: n.x, y: i === 0 ? n.y + 44 : n.y - 36 },
              )}
          </g>
        );
      })}

      <circle className="bp-node out" cx={Y.x} cy={Y.y} r={26} />
      <text className="bp-node-name" x={Y.x} y={Y.y - 4}>
        ŷ
      </text>
      <text className="bp-node-value" x={Y.x} y={Y.y + 11}>
        {fmt(ps.yhat)}
      </text>
      {has("y") && nodeSlope(fmt(ps.dy), { x: Y.x, y: Y.y + 44 })}

      <rect className="bp-error" x={E.x - 34} y={E.y - 26} width={68} height={52} rx={10} />
      <text className="bp-node-small" x={E.x} y={E.y - 8}>
        error
      </text>
      <text className="bp-node-value" x={E.x} y={E.y + 8}>
        {fmt(ps.error)}
      </text>
      <text className="bp-node-small" x={E.x} y={E.y + 20}>
        y = {fmt(ps.y)}
      </text>

      {chip({ key: "w", i: 0 }, along(X, N[0], 0.48))}
      {chip({ key: "w", i: 1 }, along(X, N[1], 0.48))}
      {chip({ key: "b", i: 0 }, { x: N[0].x, y: N[0].y - 54 })}
      {chip({ key: "b", i: 1 }, { x: N[1].x, y: N[1].y + 42 })}
      {chip({ key: "v", i: 0 }, along(N[0], Y, 0.52))}
      {chip({ key: "v", i: 1 }, along(N[1], Y, 0.52))}
      {chip({ key: "c", i: 0 }, { x: Y.x, y: Y.y - 56 })}
    </svg>
  );
}
