import { useEffect, useRef } from "react";
import type { MLPNetwork } from "../../core/model";
import { diverging, divergingCss, setupCanvas, useSize, type RGB } from "../../ui/canvas";

const tmp: RGB = [0, 0, 0];
const FONT = '"Inter Variable", system-ui, sans-serif';
const MONO = '"JetBrains Mono Variable", ui-monospace, monospace';

/** Map a layer's values to −1…1 for coloring: bounded activations as they are, others by their largest value. */
function normalize(values: number[], activation?: string): number[] {
  if (activation === "tanh") return values;
  if (activation === "sigmoid") return values.map((v) => v * 2 - 1);
  const max = Math.max(1e-6, ...values.map(Math.abs));
  return values.map((v) => v / max);
}

/** Shorten text with an ellipsis until it fits `max` pixels. */
function fit(ctx: CanvasRenderingContext2D, text: string, max: number): string {
  if (ctx.measureText(text).width <= max) return text;
  let t = text;
  while (t.length > 1 && ctx.measureText(`${t}…`).width > max) t = t.slice(0, -1);
  return `${t.trimEnd()}…`;
}

const fmt = (v: number) => (Math.abs(v) >= 10 ? v.toFixed(0) : Math.abs(v) >= 1 ? v.toFixed(1) : v.toFixed(2));

/**
 * The network as it makes one decision: inputs on the left, outputs on the right. Nodes glow with
 * their value (blue positive, orange negative); edges glow with the signal they carry (weight × value).
 * Without `values` it shows the weights alone.
 */
export function LiveNetwork({
  network,
  values,
  inputLabels,
  outputLabels,
  compact = false,
}: {
  network: MLPNetwork;
  values?: number[][] | null;
  inputLabels?: string[];
  outputLabels?: string[];
  compact?: boolean;
}) {
  const [wrap, size] = useSize<HTMLDivElement>();
  const ref = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const c = ref.current;
    const W = size.width;
    const H = size.height;
    if (!c || !W || !H) return;
    const ctx = setupCanvas(c, W, H);
    const cols = [network.inputSize, ...network.layers.map((l) => l.units)];
    const last = cols.length - 1;
    const labelFont = `${compact ? 10.5 : 11.5}px ${FONT}`;
    ctx.font = labelFont;
    const widest = (labels?: string[]) => (labels ? Math.max(...labels.map((l) => ctx.measureText(l).width)) : 0);
    const valueRoom = values ? (compact ? 30 : 36) : 0;
    // Labels get what they need up to 40% of the width each side; longer ones are shortened.
    const leftPad = Math.min(W * 0.4, (inputLabels ? widest(inputLabels) + 10 : 0) + valueRoom + 14);
    ctx.font = `600 ${compact ? 10.5 : 11.5}px ${FONT}`; // the chosen output is drawn bold
    const rightPad = Math.min(W * 0.4, (outputLabels ? widest(outputLabels) + 10 : 0) + valueRoom + 14);
    const inputRoom = leftPad - valueRoom - 24;
    const outputRoom = rightPad - valueRoom - 24;
    const x = (i: number) => leftPad + (i / last) * (W - leftPad - rightPad);
    const top = 10;
    const usable = H - top * 2;
    const slot = (n: number) => Math.min(compact ? 24 : 30, usable / Math.max(1, n));
    const y = (i: number, j: number) => H / 2 + (j - (cols[i] - 1) / 2) * slot(cols[i]);
    const radius = (i: number) => Math.max(2.5, Math.min(compact ? 8 : 10, slot(cols[i]) * 0.36));

    const shown = values ? values.map((v, i) => normalize(v, i === 0 ? undefined : network.layers[i - 1].activation)) : null;

    // Edges: the signal each weight carries right now, or the weight itself.
    network.layers.forEach((layer, li) => {
      let max = 1e-6;
      const strength = layer.weights.map((row) => row.map((w, i) => (values ? w * (values[li][i] ?? 0) : w)));
      for (const row of strength) for (const v of row) max = Math.max(max, Math.abs(v));
      strength.forEach((row, j) =>
        row.forEach((v, i) => {
          const m = Math.abs(v) / max;
          if (m < 0.04) return;
          ctx.strokeStyle = divergingCss(Math.sign(v) * (0.4 + 0.6 * m), values ? 0.08 + 0.85 * m : 0.12 + 0.6 * m);
          ctx.lineWidth = 0.5 + (values ? 2.8 : 1.8) * m;
          ctx.beginPath();
          ctx.moveTo(x(li), y(li, i));
          ctx.lineTo(x(li + 1), y(li + 1, j));
          ctx.stroke();
        }),
      );
    });

    // The strongest output is the agent's choice.
    const out = values?.[last];
    let pick = -1;
    if (out) out.forEach((v, j) => (pick < 0 || v > out[pick] ? (pick = j) : 0));

    cols.forEach((n, i) => {
      const r = radius(i);
      for (let j = 0; j < n; j += 1) {
        const cx = x(i);
        const cy = y(i, j);
        ctx.beginPath();
        ctx.arc(cx, cy, r, 0, Math.PI * 2);
        if (shown) {
          diverging(shown[i][j] ?? 0, tmp);
          ctx.fillStyle = `rgb(${tmp[0] | 0},${tmp[1] | 0},${tmp[2] | 0})`;
        } else ctx.fillStyle = "#0b0e16";
        ctx.fill();
        const chosen = i === last && j === pick;
        ctx.strokeStyle = chosen ? "#34d399" : i === 0 ? "rgba(148,163,184,0.6)" : i === last ? "rgba(52,211,153,0.55)" : "rgba(139,123,255,0.55)";
        ctx.lineWidth = chosen ? 2.4 : 1.2;
        if (chosen) {
          ctx.shadowColor = "#34d399";
          ctx.shadowBlur = 12;
        }
        ctx.stroke();
        ctx.shadowBlur = 0;
      }
    });

    // Labels with their current values.
    ctx.textBaseline = "middle";
    const label = (text: string, lx: number, ly: number, align: CanvasTextAlign, color: string, room: number, bold = false) => {
      ctx.font = `${bold ? 600 : 400} ${compact ? 10.5 : 11.5}px ${FONT}`;
      ctx.textAlign = align;
      ctx.fillStyle = color;
      if (room > 12) ctx.fillText(fit(ctx, text, room), lx, ly);
    };
    const value = (v: number, lx: number, ly: number, align: CanvasTextAlign, color: string) => {
      ctx.font = `${compact ? 9.5 : 10.5}px ${MONO}`;
      ctx.textAlign = align;
      ctx.fillStyle = color;
      ctx.fillText(fmt(v), lx, ly);
    };
    for (let j = 0; j < cols[0]; j += 1) {
      const lx = x(0) - radius(0) - 6;
      const v = values?.[0][j];
      if (v !== undefined) value(v, lx, y(0, j), "right", divergingCss(Math.max(-1, Math.min(1, shown![0][j] * 1.4)), 0.95));
      if (inputLabels) label(inputLabels[j], lx - valueRoom, y(0, j), "right", "#a3acbf", inputRoom);
    }
    for (let j = 0; j < cols[last]; j += 1) {
      const lx = x(last) + radius(last) + 6;
      const chosen = j === pick;
      if (out) value(out[j], lx, y(last, j), "left", chosen ? "#34d399" : "#6b7489");
      if (outputLabels) label(outputLabels[j], lx + valueRoom, y(last, j), "left", chosen ? "#e6e9f2" : "#a3acbf", outputRoom, chosen);
    }
  }, [network, values, inputLabels, outputLabels, size, compact]);

  return (
    <div ref={wrap} className="live-network">
      <canvas ref={ref} className="chart-canvas" />
    </div>
  );
}
