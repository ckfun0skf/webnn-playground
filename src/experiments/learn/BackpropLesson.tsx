import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { ArrowRight, Check, Pause, Play, RotateCcw, Sparkles } from "lucide-react";
import { formatNumber } from "../../ui/controls";
import type { LessonDescriptor } from "../../learn/lessons";
import { useLearn } from "../../learn/store";
import { useLessonNext } from "./next";
import { Celebration } from "./StageView";
import {
  EXAMPLE,
  FINALE,
  FINALE_GOAL,
  FINALE_RATE,
  NUDGE,
  ROUNDS,
  START,
  WEIGHTS,
  answerOf,
  averageMiss,
  batchGrad,
  missOf,
  nudgeMiss,
  pass,
  roundStarts,
  same,
  slopeOf,
  steepest,
  update,
  valueOf,
  weightName,
  withValue,
  type Pass,
  type WeightRef,
} from "./backprop";
import type { Params } from "./tinynet";

/*
 * Backpropagation, without the formulas. Every weight is a knob on the network. The answer's
 * miss shows on a gauge beside it. You wiggle each knob to find the one that matters most;
 * then you send blame backward from the miss, and watch it reach every knob in one sweep;
 * then you guess which knob a learning step turns most; and last, the network learns by
 * itself while you watch. Signal flows forward in cyan, blame flows backward in amber.
 */

const NEURON = ["#f472b6", "#22d3ee"];
const OUT = "#a99dff";
const fmt = (v: number) => formatNumber(Number((Math.abs(v) < 0.005 ? 0 : v).toFixed(2)));
const signed = (v: number) => (Math.abs(v) < 0.005 ? "0" : `${v > 0 ? "+" : "−"}${fmt(Math.abs(v))}`);
const colorOf = (r: WeightRef) => (r.key === "v" || r.key === "c" ? OUT : NEURON[r.i]);
const idOf = (r: WeightRef) => `${r.key}${r.i}`;

const STEPS = [
  { id: "bp-nudge", title: "Wiggle the knobs" },
  { id: "bp-backward", title: "Send the blame back" },
  { id: "bp-step", title: "Guess the biggest turn" },
  { id: "bp-learn", title: "Let it learn" },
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
  if (at === 0) return <Wiggle key="wiggle" {...frame} />;
  if (at === 1) return <Blame key="blame" {...frame} />;
  if (at === 2) return <Rounds key="rounds" {...frame} />;
  return <Learn key="learn" {...frame} />;
}

interface FrameProps {
  steps: { id: string; title: string; seen: boolean }[];
  at: number;
  onPick: (i: number) => void;
  next: { label: string; short: string; go: () => void } | null;
  compact: boolean;
  onSolved: () => void;
}

/** The story beside the work; the network and its gauge; the hint, knobs and buttons below. */
function Frame({
  steps,
  at,
  onPick,
  next,
  compact,
  badge,
  intro,
  outcome,
  party,
  stage,
  children,
  hint,
  actions,
  onReset,
}: FrameProps & { badge: ReactNode; intro: ReactNode; outcome: Outcome | null; party: number; stage: ReactNode; children?: ReactNode; hint: ReactNode; actions: ReactNode; onReset: () => void }) {
  const outcomeRef = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (outcome && compact) outcomeRef.current?.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }, [outcome, compact]);
  return (
    <div className="lesson-stage">
      <section className="panel lesson-story">
        <div className="story-top">
          <span className="chip story-problem">{badge}</span>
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
        <div className="bp-legend" aria-hidden>
          <span>
            <i className="signal" /> signal
          </span>
          <span>
            <i className="blame" /> blame
          </span>
          <span>
            <i className="knob" /> knob (a weight)
          </span>
        </div>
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
        {stage}
        <div className="bp-dock">
          <p className="bp-hint" aria-live="polite">
            {hint}
          </p>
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
/* Step 1: wiggle each knob, find the one that moves the miss most      */
/* ------------------------------------------------------------------ */

function Wiggle(props: FrameProps) {
  const [pulls, setPulls] = useState<Record<string, number>>({});
  const [trying, setTrying] = useState<WeightRef | null>(null);
  const [miss, setMiss] = useState<WeightRef | null>(null);
  const [done, setDone] = useState(false);
  const [party, setParty] = useState(0);
  const timer = useRef(0);
  useEffect(() => () => clearTimeout(timer.current), []);

  const base = pass(START, EXAMPLE.x, EXAMPLE.y);
  const p = trying ? withValue(START, trying, valueOf(START, trying) + NUDGE) : START;
  const ps = pass(p, EXAMPLE.x, EXAMPLE.y);
  const tried = WEIGHTS.filter((r) => idOf(r) in pulls).length;
  const all = tried === WEIGHTS.length;
  const best = steepest(base.grad);
  const biggest = Math.max(...Object.values(pulls).map(Math.abs), 1e-9);

  const wiggle = (r: WeightRef) => {
    setPulls((e) => ({ ...e, [idOf(r)]: nudgeMiss(START, r, EXAMPLE.x, EXAMPLE.y) }));
    setTrying(r);
    clearTimeout(timer.current);
    timer.current = window.setTimeout(() => setTrying(null), 1300);
  };
  const tap = (r: WeightRef) => {
    if (done || !all) return wiggle(r);
    if (same(r, best)) {
      setDone(true);
      setMiss(null);
      setParty((n) => n + 1);
      props.onSolved();
    } else setMiss(r);
  };
  const reset = () => {
    setPulls({});
    setTrying(null);
    setMiss(null);
    setDone(false);
  };

  const pull = (r: WeightRef) => pulls[idOf(r)];
  const hint = trying ? (
    <>
      {weightName(trying)} turned up a little: the miss {pull(trying) === 0 ? <b>didn’t change at all</b> : <b>{pull(trying) < 0 ? `shrank by ${fmt(-pull(trying))}` : `grew by ${fmt(pull(trying))}`}</b>}.
    </>
  ) : done ? (
    <>
      <b>{weightName(best)}</b> moves the miss most.
    </>
  ) : all ? (
    miss ? (
      <>{weightName(miss)} moved the miss by {fmt(Math.abs(pull(miss)))}. Look for the biggest ring.</>
    ) : (
      <>
        <b>Which knob moved the miss most?</b> Tap it.
      </>
    )
  ) : (
    <>
      Tap a knob to wiggle it. <span className="bp-count">{tried} of {WEIGHTS.length}</span>
    </>
  );

  return (
    <Frame
      {...props}
      badge={<>Input {EXAMPLE.x} · goal {EXAMPLE.y}</>}
      intro={
        <>
          <p>
            The network gets <b>{EXAMPLE.x}</b> and should answer <b>{EXAMPLE.y}</b>. It answers <b>{fmt(base.yhat)}</b>: a miss of {fmt(missOf(base))}.
          </p>
          <p>
            Every weight is a <b>knob</b>. To shrink the miss, which knob should turn? Wiggle each one and watch the gauge.
          </p>
        </>
      }
      outcome={
        done
          ? {
              head: "Found it!",
              text: (
                <>
                  <p>{weightName(best)} carries the strongest signal into the only awake neuron. Neuron 2 is asleep, so its knobs do nothing at all.</p>
                  <p>
                    But that took {WEIGHTS.length} wiggles for {WEIGHTS.length} knobs. Real networks have billions.
                  </p>
                </>
              ),
            }
          : null
      }
      party={party}
      stage={
        <Stage
          p={p}
          ps={ps}
          signal
          rings={Object.fromEntries(WEIGHTS.filter((r) => idOf(r) in pulls).map((r) => [idOf(r), Math.abs(pull(r)) / biggest]))}
          labels={Object.fromEntries(WEIGHTS.filter((r) => pull(r) === 0).map((r) => [idOf(r), "no effect"]))}
          focus={trying}
          good={done ? best : null}
          bad={miss}
          onPick={tap}
          change={trying ? pull(trying) : undefined}
        />
      }
      hint={hint}
      actions={null}
      onReset={reset}
    >
      <Chips onTap={tap} active={trying} good={done ? best : null} bad={miss} extra={(r) => (idOf(r) in pulls ? signed(pull(r)) : null)} />
    </Frame>
  );
}

/* ------------------------------------------------------------------ */
/* Step 2: blame flows backward, one layer at a time                   */
/* ------------------------------------------------------------------ */

interface Hop {
  ask: ReactNode;
  /** Knobs to tap, or words to pick. */
  knobs?: WeightRef[];
  words?: string[];
  answer: string;
  wrong: string;
}

const HOPS = (ps: Pass): Hop[] => {
  const outs: WeightRef[] = [
    { key: "v", i: 0 },
    { key: "v", i: 1 },
    { key: "c", i: 0 },
  ];
  return [
    {
      ask: <>Blame leaves the miss and reaches the output knobs first. <b>Which gets the most?</b> Tip: look at the signal each one carries.</>,
      knobs: outs,
      answer: idOf(outs.reduce((a, b) => (Math.abs(slopeOf(ps, b)) > Math.abs(slopeOf(ps, a)) ? b : a))),
      wrong: "Blame on a knob grows with the signal through it. Which output wire glows brightest?",
    },
    {
      ask: <>Neuron 2 is asleep. <b>Does blame get through it?</b></>,
      words: ["Yes", "No"],
      answer: "No",
      wrong: "A sleeping neuron doesn’t react to a small push, so nothing gets through it either way.",
    },
    {
      ask: (
        <>
          Last layer. w₁ carries the input {EXAMPLE.x}; b₁ always carries 1. <b>Which gets more blame?</b>
        </>
      ),
      knobs: [
        { key: "w", i: 0 },
        { key: "b", i: 0 },
      ],
      answer: "w0",
      wrong: "The same blame arrives at both. The one carrying the stronger signal gets more.",
    },
  ];
};

/** What each hop lights up: wires blame flows back along, and knobs it reaches. */
const REACH: { wires: string[]; knobs: string[] }[] = [
  { wires: ["e"], knobs: [] },
  { wires: ["e", "v0", "v1", "c0"], knobs: ["v0", "v1", "c0"] },
  { wires: ["e", "v0", "v1", "c0"], knobs: ["v0", "v1", "c0"] },
  { wires: ["e", "v0", "v1", "c0", "w0", "w1", "b0", "b1"], knobs: ["v0", "v1", "c0", "w0", "w1", "b0", "b1"] },
];

function Blame(props: FrameProps) {
  const ps = useMemo(() => pass(START, EXAMPLE.x, EXAMPLE.y), []);
  const hops = useMemo(() => HOPS(ps), [ps]);
  const [hop, setHop] = useState(0);
  const [wrong, setWrong] = useState<string | null>(null);
  const [party, setParty] = useState(0);
  const done = hop >= hops.length;
  const reach = REACH[hop];
  const best = steepest(ps.grad);
  const biggest = Math.max(...WEIGHTS.map((r) => Math.abs(slopeOf(ps, r))));

  const pick = (choice: string) => {
    if (done) return;
    if (choice !== hops[hop].answer) return setWrong(choice);
    setWrong(null);
    setHop(hop + 1);
    if (hop + 1 === hops.length) {
      setParty((n) => n + 1);
      props.onSolved();
    }
  };
  const reset = () => {
    setHop(0);
    setWrong(null);
  };
  const q = done ? null : hops[hop];
  const rings = Object.fromEntries(reach.knobs.map((id) => [id, Math.abs(slopeOf(ps, WEIGHTS.find((r) => idOf(r) === id)!)) / biggest]));

  return (
    <Frame
      {...props}
      badge={<>Input {EXAMPLE.x} · goal {EXAMPLE.y}</>}
      intro={
        <>
          <p>
            <b>Backpropagation</b> finds every knob’s pull in one sweep, instead of one wiggle per knob.
          </p>
          <p>
            The miss sends <b>blame</b> backward along the wires. A knob gets more blame when more signal went through it on the way forward.
          </p>
        </>
      }
      outcome={
        done
          ? {
              head: "That’s backpropagation",
              text: (
                <>
                  <p>One sweep back gave every knob its blame — the same order your {WEIGHTS.length} wiggles found, with {weightName(best)} on top.</p>
                  <p>However many knobs a network has, one sweep back is enough.</p>
                </>
              ),
            }
          : null
      }
      party={party}
      stage={
        <Stage
          p={START}
          ps={ps}
          signal
          back={reach.wires}
          hot={hop >= 2 ? [0] : []}
          blocked={hop >= 2}
          rings={rings}
          good={done ? best : null}
          bad={wrong && q?.knobs ? (q.knobs.find((r) => idOf(r) === wrong) ?? null) : null}
          onPick={q?.knobs ? (r) => pick(idOf(r)) : undefined}
          pickable={q?.knobs ? (r) => q.knobs!.some((k) => same(k, r)) : undefined}
        />
      }
      hint={
        done ? (
          <>Every knob has its blame. The biggest ring turns most when the network learns.</>
        ) : (
          <>
            <span className="bp-count">
              {hop + 1} of {hops.length}
            </span>{" "}
            {q!.ask}
            {wrong && <span className="bp-wrong-text"> {q!.wrong}</span>}
          </>
        )
      }
      actions={
        q?.words ? (
          <div className="bp-options" role="group" aria-label="Answers">
            {q.words.map((w) => (
              <button key={w} className={`btn ${wrong === w ? "bp-wrong" : ""}`} onClick={() => pick(w)}>
                {w}
              </button>
            ))}
          </div>
        ) : null
      }
      onReset={reset}
    >
      {q?.knobs ? (
        <Chips only={q.knobs} onTap={(r) => pick(idOf(r))} bad={wrong ? (q.knobs.find((r) => idOf(r) === wrong) ?? null) : null} />
      ) : done ? (
        <Chips good={best} extra={(r) => <Meter k={Math.abs(slopeOf(ps, r)) / biggest} />} />
      ) : null}
    </Frame>
  );
}

/* ------------------------------------------------------------------ */
/* Step 3: guess which knob a learning step turns most                 */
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
  const after = update(p, ps.grad);
  const psAfter = pass(after, round.x, round.y);
  const turn = (r: WeightRef) => valueOf(after, r) - valueOf(p, r);
  const biggest = Math.max(...WEIGHTS.map((r) => Math.abs(turn(r))), 1e-9);
  const shown = stepped || done;

  const learn = () => {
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
      You called <b>{right} of {ROUNDS.length}</b>.
    </>
  ) : stepped ? (
    <>
      <b>{same(guess, winner) ? "Right!" : `${weightName(winner)} turned most.`}</b> {round.why}
    </>
  ) : guess ? (
    <>
      You picked <b>{weightName(guess)}</b>. Press Learn and watch.
    </>
  ) : (
    <>
      <span className="bp-count">
        {k + 1} of {ROUNDS.length}
      </span>{" "}
      Input <b>{fmt(round.x)}</b>, goal <b>{fmt(round.y)}</b>. <b>Which knob will turn most?</b> Tap it.
    </>
  );

  return (
    <Frame
      {...props}
      badge={<>Three new examples</>}
      intro={
        <>
          <p>
            <b>Learning</b> turns every knob against its blame, a little. Big blame, big turn.
          </p>
          <p>You can read it off the glow: a strong signal, into an awake neuron. Guess which knob turns most, then press Learn.</p>
        </>
      }
      outcome={
        done
          ? {
              head: "You read the network",
              text: (
                <>
                  <p>
                    You called {right} of {ROUNDS.length}. Each example woke different neurons, so a different knob turned most each time.
                  </p>
                </>
              ),
            }
          : null
      }
      party={party}
      stage={
        <Stage
          p={shown ? after : p}
          ps={shown ? psAfter : ps}
          signal
          back={shown ? ["e", "v0", "v1", "c0", "w0", "w1", "b0", "b1"] : undefined}
          blameFrom={ps}
          rings={shown ? Object.fromEntries(WEIGHTS.map((r) => [idOf(r), Math.abs(turn(r)) / biggest])) : undefined}
          labels={shown ? Object.fromEntries(WEIGHTS.map((r) => [idOf(r), signed(turn(r))])) : undefined}
          focus={guess}
          good={shown ? winner : null}
          bad={stepped && !same(guess, winner) ? guess : null}
          onPick={shown ? undefined : setGuess}
          ghost={shown ? ps.yhat : undefined}
        />
      }
      hint={hint}
      actions={
        stepped ? (
          <button className="btn primary" onClick={nextRound}>
            {k + 1 < ROUNDS.length ? "Next example" : "Finish"}
            <ArrowRight size={15} />
          </button>
        ) : (
          <button className="btn primary" onClick={learn} disabled={!guess} title={guess ? undefined : "Pick a knob first"}>
            <Sparkles size={15} />
            Learn
          </button>
        )
      }
      onReset={reset}
    >
      <Chips onTap={shown ? undefined : setGuess} active={guess} good={shown ? winner : null} extra={(r) => (shown ? signed(turn(r)) : same(r, guess) ? "your pick" : null)} />
    </Frame>
  );
}

/* ------------------------------------------------------------------ */
/* Step 4: the network learns by itself                                */
/* ------------------------------------------------------------------ */

function Learn(props: FrameProps) {
  const [p, setP] = useState<Params>(START);
  const [steps, setSteps] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [trail, setTrail] = useState<Params[]>([]);
  const [done, setDone] = useState(false);
  const [party, setParty] = useState(0);
  const miss = averageMiss(p, FINALE);
  const start = useMemo(() => averageMiss(START, FINALE), []);
  const shownEx = FINALE[steps % FINALE.length];
  const ps = pass(p, shownEx.x, shownEx.y);
  const grad = batchGrad(p, FINALE);
  const biggest = Math.max(...WEIGHTS.map((r) => Math.abs(valueOf(grad, r))), 1e-9);

  const latest = useRef({ p, steps, done, onSolved: props.onSolved });
  latest.current = { p, steps, done, onSolved: props.onSolved };
  useEffect(() => {
    if (!playing) return;
    const t = window.setInterval(() => {
      const { p, steps, done, onSolved } = latest.current;
      const next = update(p, batchGrad(p, FINALE), FINALE_RATE);
      setP(next);
      setSteps(steps + 1);
      if (steps % 6 === 0) setTrail((tr) => [...tr.slice(-5), p]);
      if (!done && averageMiss(next, FINALE) <= FINALE_GOAL) {
        setDone(true);
        setPlaying(false);
        setParty((n) => n + 1);
        onSolved();
      }
    }, 130);
    return () => clearInterval(t);
  }, [playing]);

  const reset = () => {
    setP(START);
    setSteps(0);
    setTrail([]);
    setPlaying(false);
    setDone(false);
  };

  return (
    <Frame
      {...props}
      badge={<>{FINALE.length} examples</>}
      intro={
        <>
          <p>Now let it learn by itself: the same sweep back and turn of the knobs, over and over, on all {FINALE.length} examples at once.</p>
          <p>Press play and watch the line bend toward the dots.</p>
        </>
      }
      outcome={
        done
          ? {
              head: "Lesson complete",
              text: (
                <>
                  <p>
                    It learned in {steps} steps: the average miss fell from {fmt(start)} to {fmt(miss)}.
                  </p>
                  <p>Every network you train here learns this way — the GPT included, with far more knobs.</p>
                </>
              ),
            }
          : null
      }
      party={party}
      stage={
        <Stage p={p} ps={ps} signal back={playing ? ["e", "v0", "v1", "c0", "w0", "w1", "b0", "b1"] : undefined} blameFrom={ps} rings={steps ? Object.fromEntries(WEIGHTS.map((r) => [idOf(r), Math.abs(valueOf(grad, r)) / biggest])) : undefined} live />
      }
      hint={
        <>
          step <b>{steps}</b> · average miss <b className={miss <= FINALE_GOAL ? "bp-good-text" : ""}>{fmt(miss)}</b>
          {!done && <span className="muted"> · goal under {FINALE_GOAL}</span>}
        </>
      }
      actions={
        <button className="btn primary" onClick={() => setPlaying(!playing)} disabled={done}>
          {playing ? <Pause size={15} /> : <Play size={15} fill="currentColor" />}
          {playing ? "Pause" : steps ? "Keep going" : "Play"}
        </button>
      }
      onReset={reset}
    >
      <FitPlot p={p} trail={trail} fits={done} />
    </Frame>
  );
}

/** The examples as dots and the network's answer as a line, with its last few lines fading behind. */
function FitPlot({ p, trail, fits }: { p: Params; trail: Params[]; fits: boolean }) {
  const W = 640;
  const H = 170;
  const sx = (x: number) => 30 + ((x + 3) / 6) * (W - 60);
  const sy = (y: number) => H - 14 - (y / 4) * (H - 28);
  const line = (q: Params) =>
    Array.from({ length: 61 }, (_, i) => {
      const x = -3 + i * 0.1;
      return `${i ? "L" : "M"}${sx(x).toFixed(1)},${sy(Math.max(-0.5, Math.min(4.6, answerOf(q, x)))).toFixed(1)}`;
    }).join(" ");
  return (
    <svg className={`bp-plot ${fits ? "fits" : ""}`} viewBox={`0 0 ${W} ${H}`} role="img" aria-label="The examples and the network's answer">
      <line className="bp-plot-axis" x1={sx(-3)} x2={sx(3)} y1={sy(0)} y2={sy(0)} />
      {trail.map((q, i) => (
        <path key={i} className="bp-plot-ghost" d={line(q)} style={{ opacity: ((i + 1) / (trail.length + 1)) * 0.35 }} />
      ))}
      {FINALE.map((e) => (
        <line key={`m${e.x}`} className="bp-plot-miss" x1={sx(e.x)} x2={sx(e.x)} y1={sy(e.y)} y2={sy(Math.max(-0.5, Math.min(4.6, answerOf(p, e.x))))} />
      ))}
      <path className="bp-plot-line" d={line(p)} />
      {FINALE.map((e) => (
        <circle key={e.x} className="bp-plot-dot" cx={sx(e.x)} cy={sy(e.y)} r={5} />
      ))}
    </svg>
  );
}

/* ------------------------------------------------------------------ */
/* The network                                                         */
/* ------------------------------------------------------------------ */

const X = { x: 66, y: 150 };
const N = [
  { x: 288, y: 82 },
  { x: 288, y: 218 },
];
const Y = { x: 474, y: 150 };
const GAUGE = { x: 592, top: 34, bottom: 262 };
const KNOBS: Record<string, { x: number; y: number }> = {
  w0: { x: 177, y: 116 },
  w1: { x: 177, y: 184 },
  b0: { x: 288, y: 24 },
  b1: { x: 288, y: 276 },
  v0: { x: 381, y: 116 },
  v1: { x: 381, y: 184 },
  c0: { x: 474, y: 66 },
};
const gy = (v: number) => GAUGE.bottom - (Math.max(-0.3, Math.min(4.3, v)) / 4) * (GAUGE.bottom - GAUGE.top);

/** Where each wire runs, forward: from what sends the signal to what receives it. */
const WIRES: Record<string, [{ x: number; y: number }, { x: number; y: number }]> = {
  w0: [X, N[0]],
  w1: [X, N[1]],
  b0: [KNOBS.b0, N[0]],
  b1: [KNOBS.b1, N[1]],
  v0: [N[0], Y],
  v1: [N[1], Y],
  c0: [KNOBS.c0, Y],
  e: [Y, { x: GAUGE.x - 14, y: Y.y }],
};

function Stage({
  p,
  ps,
  signal,
  back,
  blameFrom,
  hot = [],
  blocked,
  rings,
  labels,
  focus,
  good,
  bad,
  onPick,
  pickable,
  change,
  ghost,
  live,
}: {
  p: Params;
  ps: Pass;
  /** Show the signal flowing forward. */
  signal?: boolean;
  /** Wires blame flows back along. */
  back?: string[];
  /** The pass whose blame flows (defaults to `ps`). */
  blameFrom?: Pass;
  /** Neurons blame has reached. */
  hot?: number[];
  /** Show blame stopping at a sleeping neuron. */
  blocked?: boolean;
  /** Ring size around each knob, 0…1. */
  rings?: Record<string, number>;
  labels?: Record<string, string>;
  focus?: WeightRef | null;
  good?: WeightRef | null;
  bad?: WeightRef | null;
  onPick?: (r: WeightRef) => void;
  pickable?: (r: WeightRef) => boolean;
  /** How much the miss just changed. */
  change?: number;
  /** Where the answer was before a step. */
  ghost?: number;
  /** Values change every frame: quick transitions. */
  live?: boolean;
}) {
  const bp = blameFrom ?? ps;
  const strength: Record<string, number> = {
    w0: Math.min(1, Math.abs(ps.x) / 2.5),
    w1: Math.min(1, Math.abs(ps.x) / 2.5),
    b0: 0.4,
    b1: 0.4,
    v0: Math.min(1, ps.h[0] / 2),
    v1: Math.min(1, ps.h[1] / 2),
    c0: 0.4,
  };
  const grads: Record<string, number> = Object.fromEntries(WEIGHTS.map((r) => [idOf(r), Math.abs(slopeOf(bp, r))]));
  const maxGrad = Math.max(...Object.values(grads), 1e-9);
  const blameOf = (id: string) => (id === "e" ? (missOf(bp) > 0.01 ? 1 : 0) : grads[id] / maxGrad);
  const path = (id: string) => {
    const [a, b] = WIRES[id];
    return `M${a.x},${a.y} L${b.x},${b.y}`;
  };
  const missTop = Math.min(gy(ps.yhat), gy(ps.y));
  const missH = Math.abs(gy(ps.yhat) - gy(ps.y));

  return (
    <svg className={`bp-stage ${live ? "live" : ""}`} viewBox="0 -32 640 362" role="img" aria-label={`Input ${fmt(ps.x)}, answer ${fmt(ps.yhat)}, goal ${fmt(ps.y)}`}>
      <defs>
        {[...NEURON, OUT].map((c, i) => (
          <radialGradient key={c} id={`bp-orb-${i}`} cx="35%" cy="30%" r="75%">
            <stop offset="0%" stopColor="#fff" stopOpacity="0.9" />
            <stop offset="25%" stopColor={c} stopOpacity="0.95" />
            <stop offset="100%" stopColor={c} stopOpacity="0.25" />
          </radialGradient>
        ))}
        <filter id="bp-glow" x="-50%" y="-50%" width="200%" height="200%">
          <feGaussianBlur stdDeviation="5" />
        </filter>
      </defs>

      {/* Wires, then the signal flowing forward, then blame flowing back. */}
      {Object.keys(WIRES).map((id) => (
        <path key={id} className={`bp-wire ${id === "e" ? "to-miss" : ""}`} d={path(id)} />
      ))}
      {signal &&
        Object.keys(strength).map((id) =>
          strength[id] > 0.01 ? <path key={`s${id}`} className="bp-flow signal" d={path(id)} style={{ strokeWidth: 1.5 + strength[id] * 4, opacity: 0.35 + strength[id] * 0.65 }} /> : null,
        )}
      {back?.map((id) => {
        const k = blameOf(id);
        return k > 0.01 ? <path key={`b${id}`} className="bp-flow blame" d={path(id)} style={{ strokeWidth: 2 + k * 6, opacity: 0.45 + k * 0.55 }} /> : null;
      })}

      {/* The input. */}
      <g transform={`translate(${X.x} ${X.y})`}>
        <circle className="bp-orb in" r={25} />
        <text className="bp-orb-cap" y={-34}>
          input
        </text>
        <text className="bp-orb-value" y={5}>
          {fmt(ps.x)}
        </text>
      </g>

      {/* The neurons: lit when awake, dark when asleep. */}
      {N.map((n, i) => {
        const awake = ps.z[i] > 0;
        return (
          <g key={i} transform={`translate(${n.x} ${n.y})`} className={`bp-neuron ${awake ? "awake" : "asleep"} ${hot.includes(i) ? "hot" : ""}`}>
            {awake && <circle className="bp-halo" r={30} style={{ fill: NEURON[i] }} filter="url(#bp-glow)" />}
            <circle className="bp-orb" r={28} style={{ fill: awake ? `url(#bp-orb-${i})` : "#151a26", stroke: NEURON[i] }} />
            <text className="bp-orb-value" y={awake ? 5 : 1}>
              {awake ? fmt(ps.h[i]) : "z z"}
            </text>
            {!awake && (
              <text className="bp-orb-cap" y={14}>
                asleep
              </text>
            )}
            {!awake && blocked && <circle className="bp-block" r={36} />}
          </g>
        );
      })}

      {/* The answer. */}
      <g transform={`translate(${Y.x} ${Y.y})`} className="bp-neuron awake">
        <circle className="bp-halo" r={32} style={{ fill: OUT }} filter="url(#bp-glow)" />
        <circle className="bp-orb" r={30} style={{ fill: "url(#bp-orb-2)", stroke: OUT }} />
        <text className="bp-orb-cap" y={46}>
          answer
        </text>
        <text className="bp-orb-value big" y={6}>
          {fmt(ps.yhat)}
        </text>
      </g>

      {/* The gauge: the goal, the answer, and the miss between them. */}
      <g className="bp-gauge">
        <line className="bp-gauge-rail" x1={GAUGE.x} x2={GAUGE.x} y1={GAUGE.top} y2={GAUGE.bottom} />
        {[0, 1, 2, 3, 4].map((v) => (
          <g key={v}>
            <line className="bp-gauge-tick" x1={GAUGE.x - 4} x2={GAUGE.x + 4} y1={gy(v)} y2={gy(v)} />
            <text className="bp-gauge-num" x={GAUGE.x + 10} y={gy(v) + 3}>
              {v}
            </text>
          </g>
        ))}
        <rect className="bp-gauge-miss" x={GAUGE.x - 4} width={8} y={0} height={1} style={{ transform: `translate(0px, ${missTop}px) scaleY(${Math.max(0.001, missH)})` }} />
        <g className="bp-gauge-goal" style={{ transform: `translate(${GAUGE.x}px, ${gy(ps.y)}px)` }}>
          <line x1={-13} x2={13} />
          <text x={-17} y={4}>
            goal
          </text>
        </g>
        {ghost !== undefined && <circle className="bp-gauge-ghost" cx={GAUGE.x} cy={gy(ghost)} r={6} />}
        <g className="bp-gauge-guess" style={{ transform: `translate(${GAUGE.x}px, ${gy(ps.yhat)}px)` }}>
          <circle r={7} />
        </g>
        <text className="bp-gauge-label" x={GAUGE.x} y={GAUGE.bottom + 24}>
          miss {fmt(missOf(ps))}
        </text>
        {change !== undefined && (
          <text key={`${change}`} className={`bp-gauge-change ${change < 0 ? "down" : change > 0 ? "up" : ""}`} x={GAUGE.x} y={GAUGE.bottom + 38}>
            {change === 0 ? "no change" : signed(change)}
          </text>
        )}
      </g>

      {/* The knobs. */}
      {WEIGHTS.map((r) => {
        const id = idOf(r);
        const at = KNOBS[id];
        const value = valueOf(p, r);
        const ring = rings?.[id];
        const can = !!onPick && (pickable ? pickable(r) : true);
        const cls = ["bp-knob", same(r, focus) ? "focus" : "", same(r, good) ? "good" : "", same(r, bad) ? "bad" : "", can ? "pickable" : "", onPick && !can ? "muted" : ""].join(" ");
        return (
          <g
            key={id}
            className={cls}
            transform={`translate(${at.x} ${at.y})`}
            onClick={can ? () => onPick!(r) : undefined}
            role={can ? "button" : undefined}
            tabIndex={can ? 0 : undefined}
            aria-label={can ? `Knob ${weightName(r)}, ${fmt(value)}` : undefined}
            onKeyDown={can ? (e) => (e.key === "Enter" || e.key === " ") && onPick!(r) : undefined}
          >
            <circle className="bp-ring" r={ring !== undefined ? 18 + ring * 12 : 16} style={{ opacity: ring ? 0.25 + ring * 0.75 : 0, strokeWidth: ring ? 2 + ring * 3 : 0 }} />
            <circle className="bp-hit" r={24} />
            <circle className="bp-knob-face" r={15} style={{ stroke: colorOf(r) }} />
            <g className="bp-needle" style={{ transform: `rotate(${Math.max(-2, Math.min(2, value)) * 65}deg)` }}>
              <line y1={-3} y2={-11} />
            </g>
            <circle className="bp-hub" r={2.4} />
            <text className="bp-knob-label" y={at.y < 40 ? -34 : 41}>
              <tspan className="name">{weightName(r)}</tspan>
              <tspan className="val"> {labels?.[id] ?? fmt(value)}</tspan>
            </text>
          </g>
        );
      })}
    </svg>
  );
}

/* ------------------------------------------------------------------ */
/* Pieces                                                              */
/* ------------------------------------------------------------------ */

/** The knobs as buttons below the network: easy to tap on a phone, with a reading each. */
function Chips({
  onTap,
  active,
  good,
  bad,
  extra,
  only,
}: {
  onTap?: (r: WeightRef) => void;
  active?: WeightRef | null;
  good?: WeightRef | null;
  bad?: WeightRef | null;
  extra?: (r: WeightRef) => ReactNode;
  only?: WeightRef[];
}) {
  const list = only ?? WEIGHTS;
  return (
    <div className="bp-chips" role={onTap ? "group" : undefined} aria-label="Knobs">
      {list.map((r) => {
        const cls = `bp-chip ${same(r, active) ? "active" : ""} ${same(r, good) ? "good" : ""} ${same(r, bad) ? "bad" : ""}`;
        const body = (
          <>
            <i style={{ background: colorOf(r) }} />
            <b>{weightName(r)}</b>
            {extra?.(r) != null && <span className="bp-chip-extra">{extra(r)}</span>}
          </>
        );
        return onTap ? (
          <button key={idOf(r)} className={cls} onClick={() => onTap(r)}>
            {body}
          </button>
        ) : (
          <span key={idOf(r)} className={cls}>
            {body}
          </span>
        );
      })}
    </div>
  );
}

function Meter({ k }: { k: number }) {
  return (
    <span className="bp-meter" aria-label={`${Math.round(k * 100)}%`}>
      <span style={{ width: `${Math.max(k > 0 ? 6 : 0, k * 100)}%` }} />
    </span>
  );
}
