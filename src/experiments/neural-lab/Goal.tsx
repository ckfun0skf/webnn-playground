import { useMemo, useRef, useState } from "react";
import { CircleHelp, GraduationCap, Play, TriangleAlert, Wrench, X } from "lucide-react";
import { optimizers } from "../../core/optim";
import { defaultsOf } from "../../core/registry";
import { datasets2d } from "../../data/datasets2d";
import { useLearn } from "../../learn/store";
import { setupCanvas } from "../../ui/canvas";
import { openCompactSection, useCompact } from "../../ui/responsive";
import { drawOutput } from "./OutputPlot";
import { runtime, useFrame, useTick } from "./runtime";
import { diagnose, type Diagnosis } from "./diagnose";
import { DEFAULT_CONFIG, useLab } from "./store";

const SEEN_KEY = "webnn-playground/lab-help-seen";
const MINI = 52;

function seen(): boolean {
  try {
    return localStorage.getItem(SEEN_KEY) === "1";
  } catch {
    return true;
  }
}

/** Live thumbnail of the examples and the network's current answer. */
function MiniOutput() {
  const ref = useRef<HTMLCanvasElement>(null);
  useFrame(() => {
    const c = ref.current;
    const s = runtime.session;
    const g = runtime.grid;
    if (!c || !s || !g) return;
    drawOutput(setupCanvas(c, MINI, MINI), MINI, MINI, s, g, { dot: 0.4 });
  });
  return <canvas ref={ref} className="chart-canvas" />;
}

/** A learning rate the optimizer trains this lab's networks well with. */
function safeLr(optimizer: string): number {
  if (optimizer === DEFAULT_CONFIG.optimizer) return Number(DEFAULT_CONFIG.hyper.lr);
  return Number(defaultsOf(optimizers.get(optimizer).hyper).lr);
}

/** New-weights restarts that did not help; after one, offer the default network instead. */
let unexplainedRetries = 0;

/** Says why training is stuck and fixes it in one tap. */
function Stuck({ d, epoch }: { d: Diagnosis; epoch: number }) {
  const unexplained = d.causes.every((c) => c.id === "luck");
  const giveUp = unexplained && unexplainedRetries >= 1;
  const fix = () => {
    const lab = useLab.getState();
    const c = lab.config;
    unexplainedRetries = unexplained ? unexplainedRetries + 1 : 0;
    // Keep the user's data; everything about the network goes back to settings that train well.
    const defaults = { ...structuredClone(DEFAULT_CONFIG), dataset: c.dataset, points: c.points, noise: c.noise, trainRatio: c.trainRatio, seed: c.seed + 1 };
    lab.set(giveUp ? defaults : d.patch, true);
    lab.setUi({ running: true });
  };
  const fixes = giveUp ? "default network" : d.causes.map((c) => c.fix).join(", ");
  return (
    <div className="lab-stuck" role="status">
      <TriangleAlert size={16} className="lab-stuck-icon" />
      <div className="lab-stuck-text">
        <b>Stuck — it’s only guessing</b>
        <span>
          {d.flat
            ? "The neurons went flat: each gives the same answer everywhere, so nothing reaches Out."
            : `No better than a coin flip after ${epoch} epochs.`}
        </span>
        {giveUp ? (
          <span>New weights didn’t help. Go back to network settings that train well — your data stays.</span>
        ) : (
          d.causes.map((c) => <span key={c.id}>{c.text}</span>)
        )}
        <button className="btn sm primary" onClick={fix}>
          <Wrench size={13} />
          {fixes.charAt(0).toUpperCase() + fixes.slice(1)} · restart
        </button>
      </div>
    </div>
  );
}

/**
 * What the network is learning, always in view above the network, with a short "how to read this"
 * that opens on the first visit.
 */
export function LabGoal() {
  useTick();
  const compact = useCompact();
  const dataset = useLab((s) => s.config.dataset);
  const running = useLab((s) => s.running);
  const setUi = useLab((s) => s.setUi);
  const [open, setOpen] = useState(() => !seen());
  const s = runtime.session;
  const classify = (s?.task ?? "classification") === "classification";
  const optimizer = useLab((st) => st.config.optimizer);
  const lr = safeLr(optimizer);
  const step = s?.step ?? 0;
  const records = s?.history.trainLoss.length ?? 0;
  // Re-check only when training moved on.
  const config = useLab((st) => st.config);
  const stuck = useMemo(() => (s ? diagnose(s, lr) : null), [s, step, records, lr, config]); // eslint-disable-line react-hooks/exhaustive-deps

  const close = () => {
    setOpen(false);
    try {
      localStorage.setItem(SEEN_KEY, "1");
    } catch {
      /* private mode: the help just opens again next time */
    }
  };

  const goal = !s?.train.length
    ? compact
      ? "No examples yet — add dots in Output."
      : "No examples yet — paint dots on the Output plot."
    : classify
      ? "Learn each dot’s color from where it sits, then color the whole plane."
      : "Learn each dot’s value from where it sits, then fill in the whole plane.";
  // Phones open a card on tap; desktops explain on hover and act on click.
  const look = compact ? "Tap" : "Hover over";

  return (
    <div className={`lab-goal ${open ? "open" : ""}`}>
      <div className="lab-goal-bar">
        {compact && (
          <button className="lab-goal-plot" aria-label="Show output" onClick={() => openCompactSection("lab", "output")}>
            <MiniOutput />
          </button>
        )}
        <div className="lab-goal-text">
          <span className="lab-goal-kicker">Goal · {datasets2d.get(dataset).label}</span>
          <span>{goal}</span>
        </div>
        <button className="icon-btn sm" aria-label={open ? "Close help" : "How to read this"} aria-expanded={open} onClick={() => (open ? close() : setOpen(true))}>
          {open ? <X size={15} /> : <CircleHelp size={16} />}
        </button>
      </div>
      {stuck && <Stuck d={stuck} epoch={s?.epoch ?? 0} />}
      {open && (
        <div className="lab-help">
          <div className="lab-help-row">
            <span className="lab-help-glyph glyph-in">x₁</span>
            <span>
              <b>In</b> — the dot’s position: <b>x₁</b> how far right, <b>x₂</b> how far up. Faded ones are ready-made shapes built from them. {look} any input to see what it means.
            </span>
          </div>
          <div className="lab-help-row">
            <span className="lab-help-glyph glyph-neuron" />
            <span>
              <b>Neurons</b> — each square shows where on the plane it fires: <b className="pos">blue</b> high, <b className="neg">orange</b> low. {compact ? "Tap one to look closer or switch it off." : "Click one to switch it off."}
            </span>
          </div>
          <div className="lab-help-row">
            <svg className="lab-help-glyph" viewBox="0 0 30 22" aria-hidden>
              <path d="M2 5 C15 5 15 17 28 17" stroke="#38bdf8" strokeWidth="3.4" fill="none" />
              <path d="M2 17 C15 17 15 5 28 5" stroke="#f59e0b" strokeWidth="1.3" fill="none" />
            </svg>
            <span>
              <b>Lines</b> — weights carrying signals; thicker is stronger. Training tunes them until <b>Out</b> matches the dots.
            </span>
          </div>
          <div className="lab-help-actions">
            {!running && !!s?.train.length && (
              <button
                className="btn primary sm"
                onClick={() => {
                  setUi({ running: true });
                  close();
                }}
              >
                <Play size={13} fill="currentColor" />
                Train and watch
              </button>
            )}
            <button
              className="btn sm"
              onClick={() => {
                close();
                useLearn.getState().start("inside-network");
              }}
            >
              <GraduationCap size={14} />
              Guided lesson
            </button>
          </div>
        </div>
      )}
    </div>
  );
}
