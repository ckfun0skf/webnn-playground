import { useEffect, useRef } from "react";
import { createRng } from "../core/tensor";
import { setupCanvas } from "../ui/canvas";

/** Shared animated-canvas helper for home-card previews. */
function useAnimatedCanvas(draw: (ctx: CanvasRenderingContext2D, w: number, h: number, t: number) => void) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    let raf = 0;
    const loop = (t: number) => {
      const c = ref.current;
      if (c) draw(setupCanvas(c, c.clientWidth, c.clientHeight), c.clientWidth, c.clientHeight, t / 1000);
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [draw]);
  return ref;
}

const spiral = (() => {
  const rng = createRng(4);
  return Array.from({ length: 160 }, (_, i) => {
    const c = i % 2;
    const t = rng();
    const r = t * 0.9 + 0.05;
    const a = t * 3.1 * Math.PI + c * Math.PI;
    return { x: r * Math.sin(a), y: r * Math.cos(a), c };
  });
})();

function drawLab(ctx: CanvasRenderingContext2D, w: number, h: number, t: number) {
  const s = Math.min(w, h) * 0.46;
  const cx = w / 2;
  const cy = h / 2;
  const cell = 7;
  const learn = 0.5 + 0.5 * Math.sin(t * 0.6);
  for (let y = 0; y < h; y += cell)
    for (let x = 0; x < w; x += cell) {
      const px = (x - cx) / s;
      const py = (y - cy) / s;
      const r = Math.hypot(px, py);
      const a = Math.atan2(px, py);
      const v = Math.sin(a - r * 3.1 * learn * Math.PI + 0.2) * Math.min(1, r * 3);
      ctx.fillStyle = v > 0 ? `rgba(56,189,248,${0.08 + 0.22 * Math.abs(v)})` : `rgba(245,158,11,${0.08 + 0.22 * Math.abs(v)})`;
      ctx.fillRect(x, y, cell, cell);
    }
  for (const p of spiral) {
    ctx.fillStyle = p.c ? "#38bdf8" : "#f59e0b";
    ctx.beginPath();
    ctx.arc(cx + p.x * s, cy + p.y * s, 2.4, 0, Math.PI * 2);
    ctx.fill();
  }
}

function drawArena(ctx: CanvasRenderingContext2D, w: number, h: number, t: number) {
  // Contours of an elongated valley with racing optimizer trails.
  const f = (x: number, y: number) => (1 - x) ** 2 + 6 * (y - x * x) ** 2;
  const map = (x: number, y: number) => [w / 2 + x * w * 0.26, h * 0.82 - (y + 0.4) * h * 0.38] as const;
  for (let k = 1; k < 14; k += 1) {
    const level = 0.05 * 1.7 ** k;
    ctx.strokeStyle = `rgba(139,123,255,${0.32 - k * 0.018})`;
    ctx.beginPath();
    for (let i = 0; i <= 160; i += 1) {
      const a = (i / 160) * Math.PI * 2;
      let r = 0.05;
      while (r < 4 && f(1 + r * Math.cos(a), 1 + r * Math.sin(a) * 0.5) < level) r += 0.02;
      const [X, Y] = map(1 + r * Math.cos(a), 1 + r * Math.sin(a) * 0.5);
      if (i) ctx.lineTo(X, Y);
      else ctx.moveTo(X, Y);
    }
    ctx.stroke();
  }
  const racers = [
    { color: "#94a3b8", lr: 0.012 },
    { color: "#f59e0b", lr: 0.006, mom: 0.9 },
    { color: "#f472b6", adam: true, lr: 0.06 },
  ];
  const steps = Math.floor((t * 60) % 260);
  for (const r of racers) {
    let x = -1.6;
    let y = 1.6;
    let vx = 0;
    let vy = 0;
    let mx = 0;
    let my = 0;
    let sx = 0;
    let sy = 0;
    ctx.strokeStyle = r.color;
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    let [X, Y] = map(x, y);
    ctx.moveTo(X, Y);
    for (let i = 1; i <= steps; i += 1) {
      const gx = -2 * (1 - x) - 24 * x * (y - x * x);
      const gy = 12 * (y - x * x);
      if (r.adam) {
        mx = 0.9 * mx + 0.1 * gx;
        my = 0.9 * my + 0.1 * gy;
        sx = 0.999 * sx + 0.001 * gx * gx;
        sy = 0.999 * sy + 0.001 * gy * gy;
        x -= (r.lr * mx / (1 - 0.9 ** i)) / (Math.sqrt(sx / (1 - 0.999 ** i)) + 1e-8);
        y -= (r.lr * my / (1 - 0.9 ** i)) / (Math.sqrt(sy / (1 - 0.999 ** i)) + 1e-8);
      } else {
        vx = (r.mom ?? 0) * vx + gx;
        vy = (r.mom ?? 0) * vy + gy;
        x -= r.lr * vx;
        y -= r.lr * vy;
      }
      [X, Y] = map(x, y);
      ctx.lineTo(X, Y);
    }
    ctx.stroke();
    ctx.fillStyle = r.color;
    ctx.shadowColor = r.color;
    ctx.shadowBlur = 12;
    ctx.beginPath();
    ctx.arc(X, Y, 4, 0, Math.PI * 2);
    ctx.fill();
    ctx.shadowBlur = 0;
  }
}

const GLYPHS = "the quick brown fox";
function drawTransformer(ctx: CanvasRenderingContext2D, w: number, h: number, t: number) {
  const n = GLYPHS.length;
  const cell = Math.min((w - 60) / n, (h - 40) / n);
  const ox = (w - cell * n) / 2;
  const oy = (h - cell * n) / 2 + 6;
  const head = Math.floor(t / 2.5) % 3;
  for (let i = 0; i < n; i += 1)
    for (let j = 0; j <= i; j += 1) {
      const d = i - j;
      const v =
        head === 0 ? Math.exp(-d * 1.2) : head === 1 ? (GLYPHS[j] === " " || j === 0 ? 0.9 : 0.08) : Math.exp(-Math.abs(d - 1) * 2);
      const pulse = 0.75 + 0.25 * Math.sin(t * 3 - i * 0.3);
      ctx.fillStyle = `rgba(${head === 1 ? "34,211,238" : "139,123,255"},${Math.min(1, v * pulse)})`;
      ctx.fillRect(ox + j * cell + 0.5, oy + i * cell + 0.5, cell - 1, cell - 1);
    }
  ctx.font = `${Math.max(8, cell * 0.7)}px 'JetBrains Mono Variable', monospace`;
  ctx.fillStyle = "#6b7489";
  ctx.textAlign = "center";
  for (let i = 0; i < n; i += 1) ctx.fillText(GLYPHS[i] === " " ? "·" : GLYPHS[i], ox + i * cell + cell / 2, oy - 5);
}

function drawEvolution(ctx: CanvasRenderingContext2D, w: number, h: number, t: number) {
  const cols = 8;
  const rows = 3;
  const gap = 6;
  const size = Math.min((w - 40 - gap * (cols - 1)) / cols, (h - 30 - gap * (rows - 1)) / rows);
  const ox = (w - (size * cols + gap * (cols - 1))) / 2;
  const oy = (h - (size * rows + gap * (rows - 1))) / 2;
  const rng = createRng(Math.floor(t * 2));
  for (let r = 0; r < rows; r += 1)
    for (let c = 0; c < cols; c += 1) {
      const x = ox + c * (size + gap);
      const y = oy + r * (size + gap);
      const best = r === 0 && c === Math.floor(t / 3) % cols;
      ctx.fillStyle = "#0b0e16";
      ctx.strokeStyle = best ? "#34d399" : "rgba(148,163,184,0.18)";
      ctx.lineWidth = best ? 2 : 1;
      ctx.fillRect(x, y, size, size);
      ctx.strokeRect(x, y, size, size);
      const g = 6;
      const cs = size / g;
      const len = 2 + rng.int(6);
      let sx = rng.int(g);
      let sy = rng.int(g);
      for (let k = 0; k < len; k += 1) {
        ctx.fillStyle = k === 0 ? "#34d399" : "rgba(52,211,153,0.5)";
        ctx.fillRect(x + sx * cs + 1, y + sy * cs + 1, cs - 2, cs - 2);
        if (rng() < 0.5) sx = Math.max(0, Math.min(g - 1, sx + (rng() < 0.5 ? -1 : 1)));
        else sy = Math.max(0, Math.min(g - 1, sy + (rng() < 0.5 ? -1 : 1)));
      }
      ctx.fillStyle = "#fb7185";
      ctx.fillRect(x + rng.int(g) * cs + 2, y + rng.int(g) * cs + 2, cs - 4, cs - 4);
    }
}

function Preview({ draw }: { draw: (ctx: CanvasRenderingContext2D, w: number, h: number, t: number) => void }) {
  const ref = useAnimatedCanvas(draw);
  return <canvas ref={ref} />;
}

export const LabPreview = () => <Preview draw={drawLab} />;
export const ArenaPreview = () => <Preview draw={drawArena} />;
export const TransformerPreview = () => <Preview draw={drawTransformer} />;
export const EvolutionPreview = () => <Preview draw={drawEvolution} />;
