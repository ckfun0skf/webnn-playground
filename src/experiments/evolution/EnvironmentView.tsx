import { useEffect, useRef } from "react";
import { setupCanvas, useSize } from "../../ui/canvas";
import "./EnvironmentView.css";

type Label = string | { label: string; value?: string | number };

interface GridView {
  type: "grid";
  width: number;
  height: number;
  cells?: { x: number; y: number; state?: string; label?: string | number }[];
  header?: Label[];
  footer?: Label[];
}

interface CanvasView {
  type: "canvas";
  width: number;
  height: number;
  background?: string;
  commands?: (
    | { op: "fillRect" | "strokeRect"; x: number; y: number; width: number; height: number; color?: string; lineWidth?: number }
    | { op: "line"; x1: number; y1: number; x2: number; y2: number; color?: string; lineWidth?: number }
    | { op: "circle"; x: number; y: number; radius: number; color?: string; stroke?: boolean; lineWidth?: number }
    | { op: "text"; text: string; x: number; y: number; color?: string; font?: string; align?: CanvasTextAlign }
  )[];
  header?: Label[];
  footer?: Label[];
}

interface MetricsView {
  type: "metrics";
  title?: string;
  metrics: { label: string; value: string | number; unit?: string }[];
}

const STATE_COLORS: Record<string, string> = {
  active: "#6ee7b7",
  success: "#10b981",
  target: "#fb7185",
  wall: "#475569",
  danger: "#ef4444",
  muted: "#334155",
};

const labelText = (l: Label) => (typeof l === "string" ? l : l.value === undefined ? l.label : `${l.label}: ${l.value}`);

function drawGrid(ctx: CanvasRenderingContext2D, v: GridView, W: number, H: number) {
  const cell = Math.min(W / v.width, H / v.height);
  const ox = (W - cell * v.width) / 2;
  const oy = (H - cell * v.height) / 2;
  ctx.fillStyle = "#131929";
  ctx.fillRect(ox, oy, cell * v.width, cell * v.height);
  if (cell > 4) {
    ctx.strokeStyle = "rgba(148,163,184,0.07)";
    ctx.lineWidth = 1;
    for (let x = 0; x <= v.width; x += 1) {
      ctx.beginPath();
      ctx.moveTo(ox + x * cell, oy);
      ctx.lineTo(ox + x * cell, oy + cell * v.height);
      ctx.stroke();
    }
    for (let y = 0; y <= v.height; y += 1) {
      ctx.beginPath();
      ctx.moveTo(ox, oy + y * cell);
      ctx.lineTo(ox + cell * v.width, oy + y * cell);
      ctx.stroke();
    }
  }
  const gap = cell > 8 ? 1 : 0;
  for (const c of v.cells ?? []) {
    ctx.fillStyle = STATE_COLORS[c.state ?? "muted"] ?? STATE_COLORS.muted;
    const r = Math.min(4, cell * 0.25);
    ctx.beginPath();
    ctx.roundRect(ox + c.x * cell + gap, oy + c.y * cell + gap, cell - gap * 2, cell - gap * 2, r);
    ctx.fill();
    if (c.state === "target" || c.state === "active") {
      ctx.shadowColor = ctx.fillStyle as string;
      ctx.shadowBlur = cell * 0.6;
      ctx.fill();
      ctx.shadowBlur = 0;
    }
  }
}

function drawCanvas(ctx: CanvasRenderingContext2D, v: CanvasView, W: number, H: number) {
  const s = Math.min(W / v.width, H / v.height);
  ctx.save();
  ctx.translate((W - v.width * s) / 2, (H - v.height * s) / 2);
  ctx.scale(s, s);
  if (v.background) {
    ctx.fillStyle = v.background;
    ctx.fillRect(0, 0, v.width, v.height);
  }
  for (const c of (v.commands ?? []).slice(0, 20000)) {
    ctx.fillStyle = c.color || "#e6e9f2";
    ctx.strokeStyle = c.color || "#e6e9f2";
    ctx.lineWidth = "lineWidth" in c ? Math.max(0.1, c.lineWidth || 1) : 1;
    if (c.op === "fillRect") ctx.fillRect(c.x, c.y, c.width, c.height);
    else if (c.op === "strokeRect") ctx.strokeRect(c.x, c.y, c.width, c.height);
    else if (c.op === "line") {
      ctx.beginPath();
      ctx.moveTo(c.x1, c.y1);
      ctx.lineTo(c.x2, c.y2);
      ctx.stroke();
    } else if (c.op === "circle") {
      ctx.beginPath();
      ctx.arc(c.x, c.y, Math.max(0, c.radius), 0, Math.PI * 2);
      if (c.stroke) ctx.stroke();
      else ctx.fill();
    } else if (c.op === "text") {
      ctx.font = c.font || "14px sans-serif";
      ctx.textAlign = c.align || "left";
      ctx.fillText(c.text, c.x, c.y);
    }
  }
  ctx.restore();
}

/** Host-side renderer for the structured views environments publish with `ctx.render(view)`. */
export function EnvironmentView({ view, compact = false }: { view: unknown; compact?: boolean }) {
  const [wrap, size] = useSize<HTMLDivElement>();
  const ref = useRef<HTMLCanvasElement>(null);
  const v = view as { type?: string; header?: Label[]; footer?: Label[] } | null;
  const drawable = v?.type === "grid" || v?.type === "canvas";

  useEffect(() => {
    if (!drawable || !ref.current || !size.width) return;
    const ctx = setupCanvas(ref.current, size.width, size.height);
    if (v!.type === "grid") drawGrid(ctx, v as GridView, size.width, size.height);
    else drawCanvas(ctx, v as CanvasView, size.width, size.height);
  }, [view, size, drawable, v]);

  if (!v) return <div className="env-view empty" />;
  if (v.type === "metrics") {
    const m = v as unknown as MetricsView;
    return (
      <div className="env-view env-metrics">
        {m.title && <b>{m.title}</b>}
        {m.metrics.map((x) => (
          <span key={x.label}>
            <span className="muted">{x.label}</span> <b className="mono">{x.value}{x.unit ?? ""}</b>
          </span>
        ))}
      </div>
    );
  }
  if (!drawable) return <pre className="env-view env-json mono">{JSON.stringify(view, null, compact ? 0 : 2)}</pre>;
  return (
    <div className="env-view">
      {!compact && v.header?.length ? <div className="env-labels">{v.header.map((l, i) => <span key={i}>{labelText(l)}</span>)}</div> : null}
      <div ref={wrap} className="env-canvas">
        <canvas ref={ref} className="chart-canvas" />
      </div>
      {!compact && v.footer?.length ? <div className="env-labels">{v.footer.map((l, i) => <span key={i}>{labelText(l)}</span>)}</div> : null}
    </div>
  );
}
