import { useRef, useState } from "react";
import { CircleHelp, GraduationCap, Play, X } from "lucide-react";
import { datasets2d } from "../../data/datasets2d";
import { useLearn } from "../../learn/store";
import { setupCanvas } from "../../ui/canvas";
import { openCompactSection, useCompact } from "../../ui/responsive";
import { drawOutput } from "./OutputPlot";
import { runtime, useFrame, useTick } from "./runtime";
import { useLab } from "./store";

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
  const tap = compact ? "Tap" : "Click";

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
      {open && (
        <div className="lab-help">
          <div className="lab-help-row">
            <span className="lab-help-glyph glyph-in">x₁</span>
            <span>
              <b>In</b> — the dot’s position. Faded inputs are extra features; {tap.toLowerCase()} one to feed it in.
            </span>
          </div>
          <div className="lab-help-row">
            <span className="lab-help-glyph glyph-neuron" />
            <span>
              <b>Neurons</b> — each square shows where on the plane it fires: <b className="pos">blue</b> high, <b className="neg">orange</b> low. {tap} one to switch it off.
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
