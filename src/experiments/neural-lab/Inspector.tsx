import { useEffect, useMemo, useRef, useState } from "react";
import { Eye, EyeOff, Trash2 } from "lucide-react";
import { Legend, LineChart, type Series } from "../../ui/LineChart";
import { formatNumber, Segmented, tipProps, Toggle } from "../../ui/controls";
import { sequential, setupCanvas, useSize, type RGB } from "../../ui/canvas";
import { HIST_BINS, HIST_RANGE } from "./engine";
import { runtime, useFrame, useTick } from "./runtime";
import { useLab } from "./store";

type Tab = "loss" | "gradients" | "weights" | "activations" | "runs";

export const LAYER_COLORS = ["#8b7bff", "#22d3ee", "#f472b6", "#fbbf24", "#34d399", "#fb7185", "#c084fc"];

export function Inspector() {
  const [tab, setTab] = useState<Tab>("loss");
  const runs = useLab((s) => s.runs);
  return (
    <section className="panel inspector" data-tour="lab-metrics">
      <header className="panel-head">
        <Segmented
          value={tab}
          onChange={setTab}
          options={[
            { value: "loss", label: "Loss" },
            { value: "gradients", label: "Gradients" },
            { value: "weights", label: "Weights" },
            { value: "activations", label: "Activations" },
            { value: "runs", label: `Runs${runs.length ? ` · ${runs.length}` : ""}` },
          ]}
        />
      </header>
      <div className="inspector-body">
        {tab === "loss" && <LossTab />}
        {tab === "gradients" && <GradientTab />}
        {tab === "weights" && <WeightsTab />}
        {tab === "activations" && <ActivationsTab />}
        {tab === "runs" && <RunsTab />}
      </div>
    </section>
  );
}

function LossTab() {
  useTick();
  const [logY, setLogY] = useState(true);
  const runs = useLab((s) => s.runs);
  const s = runtime.session;
  const h = s?.history;
  const series: Series[] = [];
  for (const r of runs.filter((r) => r.visible)) {
    series.push({ id: `r${r.id}`, label: `#${r.id} train`, color: r.color, xs: r.steps, ys: r.trainLoss, opacity: 0.55, width: 1.2, quiet: false });
  }
  if (h) {
    series.push({ id: "train", label: "Train", color: "#e6e9f2", xs: h.steps, ys: h.trainLoss, width: 2 });
    if (s.test.length) series.push({ id: "test", label: "Test", color: "#e6e9f2", xs: h.steps, ys: h.testLoss, dash: [4, 4], width: 1.6 });
  }
  const accSeries: Series[] = h && s.task === "classification"
    ? [
        { id: "tracc", label: "Train", color: "#34d399", xs: h.steps, ys: h.trainAcc, width: 2 },
        ...(s.test.length ? [{ id: "teacc", label: "Test", color: "#34d399", xs: h.steps, ys: h.testAcc, dash: [4, 4], width: 1.6 }] : []),
      ]
    : [];
  return (
    <div className="inspector-split">
      <div className="inspector-chart">
        <div className="inspector-chart-head">
          <Legend
            items={[
              { label: "Train", color: "#e6e9f2" },
              { label: "Test", color: "#e6e9f2", dash: true },
              ...runs.filter((r) => r.visible).map((r) => ({ label: `Run #${r.id}`, color: r.color })),
            ]}
          />
          <div style={{ width: 92 }}>
            <Toggle label="Log" value={logY} onChange={setLogY} />
          </div>
        </div>
        <LineChart series={series} logY={logY} xLabel="step" />
      </div>
      {accSeries.length > 0 && (
        <div className="inspector-chart narrow">
          <div className="inspector-chart-head">
            <Legend items={[{ label: "Accuracy", color: "#34d399" }]} />
          </div>
          <LineChart series={accSeries} yMin={0} yMax={1} xLabel="step" formatY={(v) => `${Math.round(v * 100)}%`} />
        </div>
      )}
    </div>
  );
}

function GradientTab() {
  useTick();
  const s = runtime.session;
  const h = s?.history;
  const layers = s?.dense.length ?? 0;
  const label = (l: number) => (l === layers - 1 ? "Output" : `Layer ${l + 1}`);
  const grad: Series[] = [];
  const ratio: Series[] = [];
  if (h) {
    for (let l = 0; l < layers; l += 1) {
      const color = LAYER_COLORS[l % LAYER_COLORS.length];
      grad.push({ id: `g${l}`, label: label(l), color, xs: h.steps, ys: h.gradNorm.map((g) => g[l]) });
      ratio.push({ id: `u${l}`, label: label(l), color, xs: h.steps, ys: h.updateRatio.map((g) => g[l]) });
    }
  }
  const legend = Array.from({ length: layers }, (_, l) => ({ label: label(l), color: LAYER_COLORS[l % LAYER_COLORS.length] }));
  return (
    <div className="inspector-split">
      <div className="inspector-chart">
        <div className="inspector-chart-head">
          <span className="inspector-caption" {...tipProps("L2 norm of ∂L/∂W per layer. Diverging lines between layers reveal vanishing or exploding gradients.", { tap: true })}>‖∇W‖ per layer</span>
          <Legend items={legend} />
        </div>
        <LineChart series={grad} logY xLabel="step" />
      </div>
      <div className="inspector-chart">
        <div className="inspector-chart-head">
          <span className="inspector-caption" {...tipProps("Relative size of each optimizer step, ‖ΔW‖ / ‖W‖. A common rule of thumb targets ≈ 1e-3.", { tap: true })}>‖ΔW‖ / ‖W‖</span>
        </div>
        <LineChart series={ratio} logY xLabel="step" />
      </div>
    </div>
  );
}

/** Histogram-over-time heat strip: x = time, y = weight value, color = density. */
function HistoryHeat({ layer }: { layer: number }) {
  const [wrap, size] = useSize<HTMLDivElement>();
  const ref = useRef<HTMLCanvasElement>(null);
  useFrame(() => {
    const s = runtime.session;
    const c = ref.current;
    if (!s || !c || !size.width) return;
    const hist = s.history.weightHist;
    const W = size.width;
    const H = size.height;
    const ctx = setupCanvas(c, W, H);
    ctx.fillStyle = "#0b0e16";
    ctx.fillRect(0, 0, W, H);
    if (!hist.length) return;
    const cols = Math.min(hist.length, Math.floor(W));
    const cw = W / cols;
    const bh = H / HIST_BINS;
    const rgb: RGB = [0, 0, 0];
    for (let x = 0; x < cols; x += 1) {
      const rec = hist[Math.floor((x / cols) * hist.length)][layer];
      if (!rec) continue;
      let max = 0;
      for (let b = 0; b < HIST_BINS; b += 1) max = Math.max(max, rec[b]);
      for (let b = 0; b < HIST_BINS; b += 1) {
        if (!rec[b]) continue;
        sequential(Math.sqrt(rec[b] / max), rgb);
        ctx.fillStyle = `rgb(${rgb[0] | 0},${rgb[1] | 0},${rgb[2] | 0})`;
        ctx.fillRect(x * cw, H - (b + 1) * bh, cw + 0.6, bh + 0.6);
      }
    }
    ctx.strokeStyle = "rgba(230,233,242,0.15)";
    ctx.beginPath();
    ctx.moveTo(0, H / 2);
    ctx.lineTo(W, H / 2);
    ctx.stroke();
  }, [size, layer]);
  return (
    <div ref={wrap} className="heat-strip">
      <canvas ref={ref} className="chart-canvas" />
    </div>
  );
}

function WeightsTab() {
  useTick();
  const s = runtime.session;
  const layers = s?.dense ?? [];
  return (
    <div className="weights-grid" style={{ gridTemplateColumns: `repeat(${Math.max(1, layers.length)}, minmax(0, 1fr))` }}>
      {layers.map((d, l) => {
        let mean = 0;
        let sq = 0;
        d.weight.data.forEach((v) => {
          mean += v;
          sq += v * v;
        });
        mean /= d.weight.size;
        const std = Math.sqrt(sq / d.weight.size - mean * mean);
        return (
          <div key={l} className="weights-cell">
            <div className="inspector-chart-head">
              <span className="inspector-caption" style={{ color: LAYER_COLORS[l % LAYER_COLORS.length] }}>
                {l === layers.length - 1 ? "Output" : `Layer ${l + 1}`}
              </span>
              <span className="mono muted" style={{ fontSize: 10.5 }}>
                σ {formatNumber(std)}
              </span>
            </div>
            <div className="heat-axis">
              <span className="mono">+{HIST_RANGE}</span>
              <span className="mono">0</span>
              <span className="mono">−{HIST_RANGE}</span>
            </div>
            <HistoryHeat layer={l} />
          </div>
        );
      })}
    </div>
  );
}

function ActivationsTab() {
  useTick();
  const s = runtime.session;
  const stats = useMemo(() => s?.activationStats(), [s, runtime.tick]); // eslint-disable-line react-hooks/exhaustive-deps
  const h = s?.history;
  if (!s || !stats || !s.config.hidden.length) return <div className="empty-note">No hidden layers</div>;
  const dead: Series[] = s.config.hidden.map((_, l) => ({
    id: `d${l}`,
    label: `Layer ${l + 1} dead`,
    color: LAYER_COLORS[l % LAYER_COLORS.length],
    xs: h!.steps,
    ys: h!.dead.map((d) => d[l]),
  }));
  const sat: Series[] = s.config.hidden.map((_, l) => ({
    id: `s${l}`,
    label: `Layer ${l + 1} saturated`,
    color: LAYER_COLORS[l % LAYER_COLORS.length],
    xs: h!.steps,
    ys: h!.saturated.map((d) => d[l]),
    dash: [4, 3],
  }));
  const anySat = s.config.hidden.some((h) => h.activation === "tanh" || h.activation === "sigmoid");
  return (
    <div className="inspector-split">
      <div className="act-hists">
        {stats.values.map((vals, l) => (
          <ActivationHistogram key={l} values={vals} color={LAYER_COLORS[l % LAYER_COLORS.length]} label={`L${l + 1} · ${s.config.hidden[l].activation}`} />
        ))}
      </div>
      <div className="inspector-chart">
        <div className="inspector-chart-head">
          <span className="inspector-caption" {...tipProps("Dead: neurons that output 0 for every training point. Saturated: tanh/sigmoid outputs pinned near their limits, where gradients vanish.", { tap: true })}>
            Dead neurons{anySat ? " · saturation" : ""}
          </span>
        </div>
        <LineChart series={anySat ? [...dead, ...sat] : dead} yMin={0} yMax={1} xLabel="step" formatY={(v) => `${Math.round(v * 100)}%`} />
      </div>
    </div>
  );
}

function ActivationHistogram({ values, color, label }: { values: Float32Array; color: string; label: string }) {
  const [wrap, size] = useSize<HTMLDivElement>();
  const ref = useRef<HTMLCanvasElement>(null);
  const { bins, lo, hi } = useMemo(() => {
    let lo = Infinity;
    let hi = -Infinity;
    values.forEach((v) => {
      lo = Math.min(lo, v);
      hi = Math.max(hi, v);
    });
    if (hi - lo < 1e-6) {
      hi += 0.5;
      lo -= 0.5;
    }
    const n = 30;
    const bins = new Float32Array(n);
    values.forEach((v) => (bins[Math.min(n - 1, Math.floor(((v - lo) / (hi - lo)) * n))] += 1));
    return { bins, lo, hi };
  }, [values]);
  useEffect(() => {
    if (!ref.current || !size.width) return;
    const ctx = setupCanvas(ref.current, size.width, size.height);
    const max = Math.max(...bins);
    const bw = size.width / bins.length;
    ctx.fillStyle = color;
    ctx.globalAlpha = 0.85;
    bins.forEach((b, i) => {
      const h = (b / max) * (size.height - 4);
      ctx.fillRect(i * bw + 0.5, size.height - h, bw - 1, h);
    });
  }, [bins, size, color]);
  return (
    <div className="act-hist">
      <div className="inspector-chart-head">
        <span className="inspector-caption" style={{ color }}>
          {label}
        </span>
        <span className="mono muted" style={{ fontSize: 10 }}>
          [{formatNumber(lo)}, {formatNumber(hi)}]
        </span>
      </div>
      <div ref={wrap} style={{ flex: 1, minHeight: 0 }}>
        <canvas ref={ref} className="chart-canvas" />
      </div>
    </div>
  );
}

function RunsTab() {
  useTick();
  const { runs, toggleRun, removeRun } = useLab();
  const s = runtime.session;
  if (!runs.length)
    return <div className="empty-note">Each reset archives the current run here for side-by-side comparison.</div>;
  return (
    <div className="runs-table">
      <div className="runs-row head">
        <span />
        <span>Configuration</span>
        <span>Steps</span>
        <span>Train</span>
        <span>Test</span>
        <span>Acc</span>
        <span />
      </div>
      {[...runs].reverse().map((r) => (
        <div key={r.id} className={`runs-row ${r.visible ? "" : "hidden"}`}>
          <i className="dot" style={{ background: r.color }} />
          <span className="runs-label">
            <b>#{r.id}</b> {r.label}
          </span>
          <span className="mono">{r.steps.at(-1) ?? 0}</span>
          <span className="mono">{formatNumber(r.finalTrain)}</span>
          <span className="mono">{Number.isFinite(r.finalTest) ? formatNumber(r.finalTest) : "—"}</span>
          <span className="mono">{Number.isFinite(r.finalAcc) ? `${(r.finalAcc * 100).toFixed(1)}%` : "—"}</span>
          <span style={{ display: "flex", gap: 2 }}>
            <button className="icon-btn sm" onClick={() => toggleRun(r.id)} {...tipProps(r.visible ? "Hide from loss chart" : "Show on loss chart")}>
              {r.visible ? <Eye size={13} /> : <EyeOff size={13} />}
            </button>
            <button className="icon-btn sm" onClick={() => removeRun(r.id)} {...tipProps("Delete run")}>
              <Trash2 size={13} />
            </button>
          </span>
        </div>
      ))}
      {s && (
        <div className="runs-row current">
          <i className="dot" style={{ background: "#e6e9f2" }} />
          <span className="runs-label">
            <b>Live</b>
          </span>
          <span className="mono">{s.step}</span>
          <span className="mono">{formatNumber(s.history.trainLoss.at(-1) ?? NaN)}</span>
          <span className="mono">{s.test.length ? formatNumber(s.history.testLoss.at(-1) ?? NaN) : "—"}</span>
          <span className="mono">{s.task === "classification" ? `${((s.history.testAcc.at(-1) ?? s.history.trainAcc.at(-1) ?? 0) * 100).toFixed(1)}%` : "—"}</span>
          <span />
        </div>
      )}
    </div>
  );
}
