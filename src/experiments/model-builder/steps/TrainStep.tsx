import { useState } from "react";
import { AlertTriangle, CheckCircle2, ChevronDown, Info, Pause, Play, RotateCcw, Sparkles, TrendingDown } from "lucide-react";
import { optimizers } from "../../../core/optim";
import { formatNumber, Segmented, Select, Slider, tipProps } from "../../../ui/controls";
import { Legend, LineChart } from "../../../ui/LineChart";
import { useBuilder } from "../store";
import type { TabularTrainer } from "../trainer";

const pct = (v: number) => (Number.isFinite(v) ? `${Math.round(v * 100)}%` : "—");

export interface Verdict {
  tone: "idle" | "learning" | "good" | "ok" | "bad";
  title: string;
  text: string;
}

/** Plain-language reading of the training curves. */
export function verdict(t: TabularTrainer | null, running: boolean, epochs: number): Verdict {
  if (!t || t.epoch === 0) return { tone: "idle", title: "Ready to train", text: "Press Train and watch the error fall as the network adjusts itself." };
  const last = t.history[t.history.length - 1];
  const hasTest = t.test.length > 0;
  const seen = hasTest ? last.test : last.train;
  if (!Number.isFinite(last.train.loss)) {
    return { tone: "bad", title: "Training blew up", text: "The learning speed is too high, so the numbers ran out of control. Lower it in the settings below and start over." };
  }
  const finished = t.epoch >= epochs;
  const prefix = running && !finished ? "So far: " : "";
  if (t.data.task === "classification") {
    const chance = 1 / t.data.outDim;
    const gap = last.train.accuracy - last.test.accuracy;
    if (hasTest && last.train.accuracy > 0.9 && gap > 0.15) {
      return { tone: "bad", title: "It’s memorizing", text: `${prefix}right on ${pct(last.train.accuracy)} of the training examples but only ${pct(last.test.accuracy)} of the held-back ones. Use a smaller network, or add more examples.` };
    }
    if (seen.accuracy >= 0.9) return { tone: "good", title: running ? "Learning well" : "Great result", text: `${prefix}right on ${pct(seen.accuracy)} of ${hasTest ? "examples it never trained on" : "its examples"}.` };
    if (running && !finished) return { tone: "learning", title: "Learning…", text: `Right on ${pct(seen.accuracy)} so far. Guessing blindly would get about ${pct(chance)}.` };
    if (seen.accuracy >= 0.7) return { tone: "ok", title: "Decent", text: `Right on ${pct(seen.accuracy)}${hasTest ? " of held-back examples" : ""}. Train longer, or try a bigger network.` };
    return { tone: "bad", title: "Struggling", text: `Right on only ${pct(seen.accuracy)} (blind guessing: ${pct(chance)}). Do the inputs really decide the answer? Try more examples, other inputs or a bigger network.` };
  }
  const target = t.data.target.kind === "number" ? t.data.target.columns : [];
  const rel = Math.max(...seen.meanError.map((e, j) => e / target[j].std));
  const err = seen.meanError.map((e, j) => `${formatNumber(e)} ${target[j].name}`).join(", ");
  if (hasTest && last.test.loss > 2.5 * last.train.loss && last.train.loss < 0.1) {
    return { tone: "bad", title: "It’s memorizing", text: `${prefix}much better on training examples than on held-back ones. Use a smaller network, or add more examples.` };
  }
  if (rel < 0.25) return { tone: "good", title: running ? "Learning well" : "Great result", text: `${prefix}typically off by ${err} on ${hasTest ? "examples it never trained on" : "its examples"}.` };
  if (running && !finished) return { tone: "learning", title: "Learning…", text: `Typically off by ${err} so far.` };
  if (rel < 0.55) return { tone: "ok", title: "Decent", text: `Typically off by ${err}. Train longer, or try a bigger network.` };
  return { tone: "bad", title: "Struggling", text: `Typically off by ${err}. Do the inputs really decide the output? Try more examples or other inputs.` };
}

const ICONS = { idle: Info, learning: TrendingDown, good: CheckCircle2, ok: Sparkles, bad: AlertTriangle };

export function TrainStep() {
  const trainer = useBuilder((s) => s.trainer);
  const running = useBuilder((s) => s.running);
  const training = useBuilder((s) => s.training);
  const setTraining = useBuilder((s) => s.setTraining);
  const setRunning = useBuilder((s) => s.setRunning);
  const ensureTrainer = useBuilder((s) => s.ensureTrainer);
  const restart = useBuilder((s) => s.restart);
  useBuilder((s) => s.tick);
  const [settingsOpen, setSettingsOpen] = useState(false);

  const t = trainer;
  const last = t?.history[t.history.length - 1];
  const classify = (t?.data.task ?? "classification") === "classification";
  const v = verdict(t, running, training.epochs);
  const Icon = ICONS[v.tone];
  const done = !!t && t.epoch >= training.epochs;

  const toggle = () => {
    if (running) return setRunning(false);
    const tr = ensureTrainer();
    if (!tr) return;
    if (tr.epoch >= training.epochs) setTraining({ epochs: Math.min(5000, training.epochs * 2) });
    setRunning(true);
  };

  const xs = t?.history.map((h) => h.epoch) ?? [];
  const series = t
    ? [
        { id: "train", label: "Training examples", color: "#8b7bff", xs, ys: t.history.map((h) => h.train.loss) },
        ...(t.test.length ? [{ id: "test", label: "Held-back examples", color: "#22d3ee", xs, ys: t.history.map((h) => h.test.loss), dash: [5, 4] }] : []),
      ]
    : [];

  const target = t?.data.target.kind === "number" ? t.data.target.columns : [];
  const score = (s: NonNullable<typeof last>["train"]) => (classify ? pct(s.accuracy) : s.meanError.length ? `±${formatNumber(s.meanError[0])}` : "—");

  return (
    <div className="train-step">
      <div className="train-bar">
        <button className={`play-btn ${running ? "running" : ""}`} data-tour="builder-train" onClick={toggle} aria-label={running ? "Pause" : "Train"}>
          {running ? <Pause size={19} fill="currentColor" /> : <Play size={19} fill="currentColor" style={{ marginLeft: 2 }} />}
        </button>
        <div className="train-label">
          <b>{running ? "Training…" : done ? "Train more" : t && t.epoch > 0 ? "Continue" : "Train"}</b>
          <span className="muted" {...tipProps("One epoch: the network has seen every training example once.", { tap: true })} data-info>
            Epoch <span className="mono">{t?.epoch ?? 0}</span> of <span className="mono">{training.epochs}</span>
          </span>
        </div>
        <div className="train-progress">
          <i style={{ width: `${Math.min(100, ((t?.epoch ?? 0) / training.epochs) * 100)}%` }} />
        </div>
        <button className="btn ghost" disabled={!t || t.epoch === 0} onClick={restart} {...tipProps("Start over from new random connections")}>
          <RotateCcw size={14} />
          Start over
        </button>
      </div>

      <div className={`verdict ${v.tone}`} data-tour="builder-verdict" aria-live="polite">
        <Icon size={18} />
        <div>
          <b>{v.title}</b>
          <span>{v.text}</span>
        </div>
      </div>

      <div className="train-stats">
        <div className="train-stat">
          <span>{classify ? "Right on training examples" : `Typical error, training (${target[0]?.name ?? ""})`}</span>
          <b className="mono">{last ? score(last.train) : "—"}</b>
        </div>
        <div className="train-stat test">
          <span>{classify ? "Right on held-back examples" : `Typical error, held back (${target[0]?.name ?? ""})`}</span>
          <b className="mono">{last && t?.test.length ? score(last.test) : "—"}</b>
        </div>
      </div>

      <div className="panel train-chart">
        <header className="panel-head">
          <div className="panel-title">Error</div>
          <div className="spacer" />
          <Legend items={series.map((s) => ({ label: s.label, color: s.color, dash: !!s.dash }))} />
        </header>
        <div className="chart-body">
          {t && t.history.length > 1 ? <LineChart series={series} logY xLabel="epoch" /> : <div className="empty-note">The error curve appears here while training.</div>}
        </div>
      </div>

      <button className="disclosure" aria-expanded={settingsOpen} onClick={() => setSettingsOpen(!settingsOpen)}>
        <ChevronDown size={15} />
        Training settings
      </button>
      {settingsOpen && (
        <div className="train-settings">
          <Slider label="Epochs" value={training.epochs} min={10} max={5000} log onChange={(v) => setTraining({ epochs: Math.round(v) })} format={(v) => String(Math.round(v))} hint="How many times to go through all training examples." />
          <Slider label="Learning speed" value={training.learningRate} min={0.0003} max={0.3} log onChange={(v) => setTraining({ learningRate: v })} hint="How big each correction is. Too high and training becomes unstable; too low and it crawls." />
          <Slider label="Held back" value={training.holdout} min={0} max={0.5} step={0.05} onChange={(v) => setTraining({ holdout: v })} format={(v) => `${Math.round(v * 100)}%`} hint="Share of examples kept aside to test the network on data it never trained on." />
          <div className="field">
            <span className="field-label" {...tipProps("Examples looked at before each correction.", { tap: true })}>
              Batch size
            </span>
            <Segmented value={training.batchSize} onChange={(v) => setTraining({ batchSize: v })} options={[4, 8, 16, 32, 64].map((v) => ({ value: v, label: String(v) }))} />
          </div>
          <Select label="Optimizer" value={training.optimizer} onChange={(id) => setTraining({ optimizer: id })} options={optimizers.list().map((o) => ({ value: o.id, label: o.label, hint: o.update, preview: <i className="dot" style={{ background: o.color }} /> }))} />
        </div>
      )}
    </div>
  );
}
