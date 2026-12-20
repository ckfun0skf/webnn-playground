import { useEffect, useRef, useState } from "react";
import { setupCanvas, useSize } from "./canvas";
import { formatNumber, useTip } from "./controls";

export interface Series {
  id: string;
  label: string;
  color: string;
  xs: ArrayLike<number>;
  ys: ArrayLike<number>;
  dash?: number[];
  width?: number;
  opacity?: number;
  /** Excluded from hover readout (e.g. faded comparison runs). */
  quiet?: boolean;
}

function niceTicks(lo: number, hi: number, count: number): number[] {
  const span = hi - lo || 1;
  const step0 = span / count;
  const mag = 10 ** Math.floor(Math.log10(step0));
  const norm = step0 / mag;
  const step = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
  const ticks: number[] = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) ticks.push(Number(v.toPrecision(10)));
  return ticks;
}

export function LineChart({
  series,
  logY = false,
  yMin,
  yMax,
  xLabel,
  formatY = formatNumber,
  height,
}: {
  series: Series[];
  logY?: boolean;
  yMin?: number;
  yMax?: number;
  xLabel?: string;
  formatY?: (v: number) => string;
  height?: number;
}) {
  const [wrap, size] = useSize<HTMLDivElement>();
  const canvas = useRef<HTMLCanvasElement>(null);
  const [hoverX, setHoverX] = useState<number | null>(null);
  const geom = useRef<{ x0: number; x1: number; left: number; right: number } | null>(null);

  useEffect(() => {
    const c = canvas.current;
    if (!c || !size.width || !size.height) return;
    const W = size.width;
    const H = size.height;
    const ctx = setupCanvas(c, W, H);
    const tf = (v: number) => (logY ? Math.log10(Math.max(v, 1e-12)) : v);

    let x0 = Infinity;
    let x1 = -Infinity;
    let y0 = Infinity;
    let y1 = -Infinity;
    for (const s of series) {
      for (let i = 0; i < s.xs.length; i += 1) {
        const y = s.ys[i];
        if (!Number.isFinite(y) || (logY && y <= 0)) continue;
        x0 = Math.min(x0, s.xs[i]);
        x1 = Math.max(x1, s.xs[i]);
        y0 = Math.min(y0, tf(y));
        y1 = Math.max(y1, tf(y));
      }
    }
    if (!Number.isFinite(x0)) {
      geom.current = null;
      return;
    }
    if (yMin !== undefined) y0 = tf(yMin);
    if (yMax !== undefined) y1 = tf(yMax);
    if (y1 - y0 < 1e-9) {
      y1 += 0.5;
      y0 -= 0.5;
    } else if (yMin === undefined || yMax === undefined) {
      const pad = (y1 - y0) * 0.08;
      if (yMax === undefined) y1 += pad;
      if (yMin === undefined) y0 -= pad;
    }
    if (x1 === x0) x1 = x0 + 1;

    const left = 44;
    const right = W - 10;
    const top = 8;
    const bottom = H - (xLabel ? 22 : 20);
    const px = (x: number) => left + ((x - x0) / (x1 - x0)) * (right - left);
    const py = (y: number) => bottom - ((tf(y) - y0) / (y1 - y0)) * (bottom - top);
    geom.current = { x0, x1, left, right };

    // Grid + axes labels
    ctx.font = "10px 'JetBrains Mono Variable', monospace";
    ctx.textBaseline = "middle";
    ctx.textAlign = "right";
    const yt = logY
      ? Array.from({ length: Math.floor(y1) - Math.ceil(y0) + 1 }, (_, i) => Math.ceil(y0) + i)
      : niceTicks(y0, y1, Math.max(2, Math.floor((bottom - top) / 34)));
    for (const t of yt) {
      const y = bottom - ((t - y0) / (y1 - y0)) * (bottom - top);
      ctx.strokeStyle = "rgba(148,163,184,0.08)";
      ctx.beginPath();
      ctx.moveTo(left, y);
      ctx.lineTo(right, y);
      ctx.stroke();
      ctx.fillStyle = "#6b7489";
      ctx.fillText(logY ? formatNumber(10 ** t) : formatY(t), left - 6, y);
    }
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (const t of niceTicks(x0, x1, Math.max(2, Math.floor((right - left) / 70)))) {
      const x = px(t);
      ctx.fillStyle = "#6b7489";
      ctx.fillText(formatNumber(t), x, bottom + 5);
    }

    // Series
    ctx.save();
    ctx.beginPath();
    ctx.rect(left, top - 2, right - left, bottom - top + 4);
    ctx.clip();
    for (const s of series) {
      if (!s.xs.length) continue;
      ctx.globalAlpha = s.opacity ?? 1;
      ctx.strokeStyle = s.color;
      ctx.lineWidth = s.width ?? 1.6;
      ctx.lineJoin = "round";
      ctx.setLineDash(s.dash ?? []);
      ctx.beginPath();
      let started = false;
      // Decimate to ~2 points per pixel for long series.
      const stride = Math.max(1, Math.floor(s.xs.length / ((right - left) * 2)));
      for (let i = 0; i < s.xs.length; i += stride) {
        const y = s.ys[i];
        if (!Number.isFinite(y) || (logY && y <= 0)) {
          started = false;
          continue;
        }
        const X = px(s.xs[i]);
        const Y = py(y);
        if (!started) {
          ctx.moveTo(X, Y);
          started = true;
        } else ctx.lineTo(X, Y);
      }
      ctx.stroke();
    }
    ctx.restore();
    ctx.setLineDash([]);
    ctx.globalAlpha = 1;

    // Hover crosshair
    if (hoverX !== null) {
      const xv = x0 + ((hoverX - left) / (right - left)) * (x1 - x0);
      ctx.strokeStyle = "rgba(230,233,242,0.25)";
      ctx.beginPath();
      ctx.moveTo(hoverX, top);
      ctx.lineTo(hoverX, bottom);
      ctx.stroke();
      const rows: { label: string; color: string; v: number }[] = [];
      for (const s of series) {
        if (s.quiet || !s.xs.length) continue;
        let best = 0;
        let lo = 0;
        let hi = s.xs.length - 1;
        while (lo <= hi) {
          const mid = (lo + hi) >> 1;
          if (s.xs[mid] < xv) lo = mid + 1;
          else hi = mid - 1;
        }
        best = Math.min(s.xs.length - 1, Math.max(0, lo));
        if (best > 0 && Math.abs(s.xs[best - 1] - xv) < Math.abs(s.xs[best] - xv)) best -= 1;
        const v = s.ys[best];
        if (!Number.isFinite(v)) continue;
        rows.push({ label: s.label, color: s.color, v });
        ctx.fillStyle = s.color;
        ctx.beginPath();
        ctx.arc(px(s.xs[best]), py(v), 3.2, 0, Math.PI * 2);
        ctx.fill();
      }
      const rect = c.getBoundingClientRect();
      useTip.getState().show(rect.left + hoverX, rect.top + 10, (
        <div style={{ display: "grid", gap: 3 }}>
          <span className="muted mono">{xLabel ?? "x"} {formatNumber(xv)}</span>
          {rows.map((r) => (
            <span key={r.label} style={{ display: "flex", gap: 8, alignItems: "center" }}>
              <i className="dot" style={{ background: r.color }} />
              <span style={{ flex: 1 }}>{r.label}</span>
              <b className="mono">{formatY(r.v)}</b>
            </span>
          ))}
        </div>
      ));
    }
  }, [series, size, logY, yMin, yMax, hoverX, xLabel, formatY]);

  const hasData = series.some((s) => s.xs.length > 0);
  return (
    <div ref={wrap} className="chart-wrap" style={height ? { height } : undefined}>
      {hasData ? (
        <canvas
          ref={canvas}
          className="chart-canvas"
          onPointerMove={(e) => {
            const g = geom.current;
            const x = e.nativeEvent.offsetX;
            setHoverX(g && x >= g.left && x <= g.right ? x : null);
          }}
          onPointerLeave={() => {
            setHoverX(null);
            useTip.getState().hide();
          }}
        />
      ) : (
        <div className="empty-note">—</div>
      )}
    </div>
  );
}

export function Legend({ items }: { items: { label: string; color: string; dash?: boolean }[] }) {
  return (
    <div className="chart-legend">
      {items.map((i) => (
        <span key={i.label}>
          <i style={{ background: i.dash ? `repeating-linear-gradient(90deg, ${i.color} 0 3px, transparent 3px 5px)` : i.color }} />
          {i.label}
        </span>
      ))}
    </div>
  );
}
