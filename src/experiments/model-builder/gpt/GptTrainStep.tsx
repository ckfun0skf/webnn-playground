import { useState } from "react";
import { AlertTriangle, ChevronDown, Info, Pause, Play, RotateCcw, TrendingDown } from "lucide-react";
import { formatNumber, Segmented, Slider, tipProps } from "../../../ui/controls";
import { Legend, LineChart } from "../../../ui/LineChart";
import { gptClient, modelKey, useGpt } from "./store";
import { formatDuration } from "./ModelStep";
import { SaveButton } from "../../../library/SaveButton";
import { gptAsset } from "../library";

export function GptTrainStep() {
  const s = useGpt();
  const [settingsOpen, setSettingsOpen] = useState(false);
  const stale = s.builtWith !== modelKey(s);
  const running = s.status === "running";
  const { progress, training } = s;
  const loss = progress.loss.at(-1);
  const val = progress.valLoss.at(-1);
  const V = s.vocab.length;
  const done = !stale && progress.step >= training.steps;
  const remaining = running && progress.tokensPerSec > 0 ? ((training.steps - progress.step) * training.batch * s.shape.context) / progress.tokensPerSec : null;

  const toggle = () => {
    if (running) return gptClient.pause();
    if (stale) gptClient.build();
    else if (done) s.setTraining({ steps: Math.min(20000, training.steps * 2) });
    gptClient.play();
  };

  const series = [
    { id: "train", label: "Training text", color: "#8b7bff", xs: progress.steps, ys: progress.loss, width: 1.6 },
    { id: "val", label: "Held-back text", color: "#22d3ee", xs: progress.valSteps, ys: progress.valLoss, width: 2, dash: [5, 4] },
  ];
  const guess = loss !== undefined && Number.isFinite(loss) && !stale ? Math.exp(loss) : null;
  const memorizing = guess !== null && val !== undefined && progress.step > 150 && val - loss! > 0.8;

  return (
    <div className="train-step">
      <div className="train-bar">
        <button className={`play-btn ${running ? "running" : ""}`} data-tour="gpt-train" onClick={toggle} aria-label={running ? "Pause" : "Train"} disabled={s.status === "loading"}>
          {running ? <Pause size={19} fill="currentColor" /> : <Play size={19} fill="currentColor" style={{ marginLeft: 2 }} />}
        </button>
        <div className="train-label">
          <b>{running ? "Training…" : stale ? "Train" : done ? "Train more" : progress.step > 0 ? "Continue" : "Train"}</b>
          <span className="muted">
            Step <span className="mono">{stale ? 0 : progress.step}</span> of <span className="mono">{training.steps.toLocaleString()}</span>
            {remaining !== null && ` · ${formatDuration(remaining)} left`}
          </span>
        </div>
        <div className="train-progress">
          <i style={{ width: `${stale ? 0 : Math.min(100, (progress.step / training.steps) * 100)}%` }} />
        </div>
        <button className="btn ghost" disabled={stale || progress.step === 0} onClick={() => useGpt.setState((x) => ({ seed: x.seed + 1, builtWith: null }))} {...tipProps("Start over from new random weights")}>
          <RotateCcw size={14} />
          Start over
        </button>
        {!stale && progress.step > 0 && !running && <SaveButton key={progress.step} label="Save" tip="Save the trained model to your library" make={gptAsset} small={false} />}
      </div>

      {s.status === "error" && s.error && (
        <div className="verdict bad">
          <AlertTriangle size={18} />
          <div>
            <b>Training stopped</b>
            <span>{s.error}</span>
          </div>
        </div>
      )}

      {stale && s.builtWith && (
        <div className="verdict idle">
          <Info size={18} />
          <div>
            <b>Settings changed</b>
            <span>Training starts over with the new text, tokenizer or size.</span>
          </div>
        </div>
      )}

      <div className={`verdict ${guess === null ? "idle" : memorizing ? "ok" : guess < 3 ? "good" : "learning"}`} data-tour="gpt-verdict">
        {guess === null ? <Info size={18} /> : memorizing ? <AlertTriangle size={18} /> : <TrendingDown size={18} />}
        <div>
          <b>{guess === null ? "Ready to train" : `Choosing between about ${guess < 10 ? guess.toFixed(1) : Math.round(guess)} tokens`}</b>
          <span>
            {guess === null
              ? "Training shows the network a piece of text and asks it, at every position, to guess the next token."
              : memorizing
                ? "It does much worse on the held-back text: it is memorizing your text rather than learning its patterns. More text, or a smaller model, helps."
                : `At the start it guessed blindly among all ${V} tokens. The fewer it hesitates between, the better it predicts your text.`}
          </span>
        </div>
      </div>

      <div className="train-stats">
        <div className="train-stat">
          <span>Error on training text</span>
          <b className="mono">{loss !== undefined && !stale ? formatNumber(loss) : "—"}</b>
        </div>
        <div className="train-stat test">
          <span>Error on held-back text</span>
          <b className="mono">{val !== undefined && !stale ? formatNumber(val) : "—"}</b>
        </div>
      </div>

      <div className="panel train-chart">
        <header className="panel-head">
          <div className="panel-title">Error</div>
          <div className="spacer" />
          <Legend items={series.map((x) => ({ label: x.label, color: x.color, dash: !!x.dash }))} />
        </header>
        <div className="chart-body">{!stale && progress.steps.length > 1 ? <LineChart series={series} xLabel="step" /> : <div className="empty-note">The error curve appears here while training.</div>}</div>
      </div>

      {!stale && s.samples.length > 0 && (
        <div className="panel gpt-samples">
          <header className="panel-head">
            <div className="panel-title">What it writes now</div>
          </header>
          <div className="panel-body">
            {s.samples.map((x) => (
              <div key={x.step} className="gpt-sample">
                <span className="mono muted">step {x.step}</span>
                <pre className="mono">{x.text}</pre>
              </div>
            ))}
          </div>
        </div>
      )}

      <button className="disclosure" aria-expanded={settingsOpen} onClick={() => setSettingsOpen(!settingsOpen)}>
        <ChevronDown size={15} />
        Training settings
      </button>
      {settingsOpen && (
        <div className="train-settings">
          <Slider label="Steps" value={training.steps} min={100} max={20000} log onChange={(v) => s.setTraining({ steps: Math.round(v) })} format={(v) => Math.round(v).toLocaleString()} hint="How many corrections to make. Each step trains on one batch of text snippets." />
          <Slider label="Learning speed" value={training.lr} min={0.0003} max={0.03} log onChange={(v) => s.setTraining({ lr: v })} hint="How big each correction is." />
          <div className="field">
            <span className="field-label" {...tipProps("Text snippets per step.", { tap: true })}>
              Batch size
            </span>
            <Segmented value={training.batch} onChange={(v) => s.setTraining({ batch: v })} options={[4, 8, 12, 16, 24].map((v) => ({ value: v, label: String(v) }))} />
          </div>
        </div>
      )}
    </div>
  );
}
