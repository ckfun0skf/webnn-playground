import { useRef } from "react";
import { DOMAIN } from "../../data/datasets2d";
import { CLASS_COLORS, CLASS_RGB, diverging, divergingCss, setupCanvas, useSize, type RGB } from "../../ui/canvas";
import { formatNumber, useTip } from "../../ui/controls";
import { runtime, useFrame } from "./runtime";
import { useLab } from "./store";
import type { GridTrace, LabSession } from "./engine";

const tmp: RGB = [0, 0, 0];

const offscreenCanvas = typeof document !== "undefined" ? document.createElement("canvas") : (null as unknown as HTMLCanvasElement);

/**
 * Draw the network's answer over the input plane plus the example points.
 * `dot` scales the points (thumbnails draw them smaller).
 */
export function drawOutput(
  ctx: CanvasRenderingContext2D,
  W: number,
  H: number,
  s: LabSession,
  g: GridTrace,
  { showTest = false, discretize = false, dot = 1 }: { showTest?: boolean; discretize?: boolean; dot?: number } = {},
): void {
  // Surface → offscreen at grid resolution, then scaled up with smoothing.
  const off = offscreenCanvas;
  off.width = g.res;
  off.height = g.res;
  const octx = off.getContext("2d")!;
  const img = octx.createImageData(g.res, g.res);
  const n = g.res * g.res;
  const C = s.outputs;
  for (let i = 0; i < n; i += 1) {
    let r: number;
    let gg: number;
    let b: number;
    if (s.task === "classification") {
      let best = 0;
      for (let k = 1; k < C; k += 1) if (g.output[i * C + k] > g.output[i * C + best]) best = k;
      let cr = 0;
      let cg = 0;
      let cb = 0;
      if (discretize) [cr, cg, cb] = CLASS_RGB[best % CLASS_RGB.length];
      else
        for (let k = 0; k < C; k += 1) {
          const p = g.output[i * C + k];
          const rgb = CLASS_RGB[k % CLASS_RGB.length];
          cr += rgb[0] * p;
          cg += rgb[1] * p;
          cb += rgb[2] * p;
        }
      const p = g.output[i * C + best];
      const conf = discretize ? 1 : Math.max(0, (p - 1 / C) / (1 - 1 / C));
      const a = 0.16 + 0.52 * conf;
      r = 12 + (cr - 12) * a;
      gg = 15 + (cg - 15) * a;
      b = 22 + (cb - 22) * a;
    } else {
      const v = discretize ? Math.round(g.output[i] * 4) / 4 : g.output[i];
      diverging(v, tmp);
      [r, gg, b] = tmp;
      r = 12 + (r - 12) * 0.75;
      gg = 15 + (gg - 15) * 0.75;
      b = 22 + (b - 22) * 0.75;
    }
    img.data[i * 4] = r;
    img.data[i * 4 + 1] = gg;
    img.data[i * 4 + 2] = b;
    img.data[i * 4 + 3] = 255;
  }
  octx.putImageData(img, 0, 0);
  ctx.imageSmoothingEnabled = !discretize;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(off, 0, 0, W, H);

  // Axes
  ctx.strokeStyle = "rgba(230,233,242,0.08)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(W / 2, 0);
  ctx.lineTo(W / 2, H);
  ctx.moveTo(0, H / 2);
  ctx.lineTo(W, H / 2);
  ctx.stroke();

  // Points
  const toX = (x: number) => ((x + DOMAIN) / (2 * DOMAIN)) * W;
  const toY = (y: number) => ((DOMAIN - y) / (2 * DOMAIN)) * H;
  const drawPoint = (p: { x: number; y: number; label: number }, test: boolean) => {
    const fill = s.task === "classification" ? CLASS_COLORS[p.label % 4] : divergingCss(p.label);
    ctx.beginPath();
    ctx.arc(toX(p.x), toY(p.y), (test ? 4.2 : 3.6) * dot, 0, Math.PI * 2);
    if (test) {
      ctx.fillStyle = "rgba(6,8,13,0.85)";
      ctx.fill();
      ctx.strokeStyle = fill;
      ctx.lineWidth = 2;
      ctx.stroke();
    } else {
      ctx.fillStyle = fill;
      ctx.fill();
      ctx.strokeStyle = "rgba(6,8,13,0.9)";
      ctx.lineWidth = 1.2;
      ctx.stroke();
    }
  };
  for (const p of s.train) drawPoint(p, false);
  if (showTest) for (const p of s.test) drawPoint(p, true);
}

/** Decision surface over the input plane plus the data points; click to paint new points. */
export function OutputPlot() {
  const [wrap, size] = useSize<HTMLDivElement>();
  const canvas = useRef<HTMLCanvasElement>(null);
  const showTest = useLab((s) => s.showTest);
  const discretize = useLab((s) => s.discretize);
  const painting = useLab((s) => s.painting);
  const paintClass = useLab((s) => s.paintClass);

  useFrame(() => {
    const c = canvas.current;
    const g = runtime.grid;
    const s = runtime.session;
    if (!c || !g || !s || !size.width) return;
    const W = size.width;
    const H = size.height;
    const ctx = setupCanvas(c, W, H);

    drawOutput(ctx, W, H, s, g, { showTest, discretize });
  }, [size, showTest, discretize]);

  const toData = (e: React.MouseEvent) => {
    const rect = canvas.current!.getBoundingClientRect();
    return {
      x: ((e.clientX - rect.left) / rect.width) * 2 * DOMAIN - DOMAIN,
      y: DOMAIN - ((e.clientY - rect.top) / rect.height) * 2 * DOMAIN,
    };
  };

  return (
    <div ref={wrap} className={`output-plot ${painting ? "painting" : ""}`}>
      <canvas
        ref={canvas}
        className="chart-canvas"
        style={painting ? { cursor: "crosshair" } : undefined}
        onPointerMove={(e) => {
          const s = runtime.session;
          if (!s) return;
          const { x, y } = toData(e);
          const out = s.predict(x, y);
          let body: React.ReactNode;
          if (s.task === "classification") {
            let sum = 0;
            const m = Math.max(...out);
            const ex = Array.from(out, (v) => Math.exp(v - m));
            ex.forEach((v) => (sum += v));
            body = ex.map((v, k) => (
              <span key={k} style={{ display: "flex", alignItems: "center", gap: 6 }}>
                <i className="dot" style={{ background: CLASS_COLORS[k % 4] }} />
                <span style={{ width: 70, height: 5, borderRadius: 4, background: "rgba(148,163,184,0.15)", overflow: "hidden" }}>
                  <span style={{ display: "block", height: "100%", width: `${(v / sum) * 100}%`, background: CLASS_COLORS[k % 4] }} />
                </span>
                <span className="mono">{((v / sum) * 100).toFixed(1)}%</span>
              </span>
            ));
          } else body = <span className="mono">ŷ = {formatNumber(out[0])}</span>;
          useTip.getState().show(e.clientX, e.clientY, (
            <div style={{ display: "grid", gap: 4 }}>
              <span className="muted mono">
                ({x.toFixed(2)}, {y.toFixed(2)})
              </span>
              {body}
              {painting && <span className="muted">Click to add a point</span>}
            </div>
          ));
        }}
        onPointerLeave={() => useTip.getState().hide()}
        onClick={(e) => {
          const s = runtime.session;
          if (!painting || !s) return;
          s.addPoint({ ...toData(e), label: paintClass });
          runtime.refresh();
        }}
      />
    </div>
  );
}
