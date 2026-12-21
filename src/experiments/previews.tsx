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
export const LearnPreview = () => <Preview draw={drawBasics} />;
export const ArenaPreview = () => <Preview draw={drawArena} />;
export const TransformerPreview = () => <Preview draw={drawTransformer} />;
export const EvolutionPreview = () => <Preview draw={drawEvolution} />;

function drawBuilder(ctx: CanvasRenderingContext2D, w: number, h: number, t: number) {
  // A table of examples feeding a small network whose answer column fills in.
  const rows = 7;
  const cols = 3;
  const cw = Math.min(46, w * 0.11);
  const rh = Math.min(18, (h * 0.7) / rows);
  const tx = w * 0.07;
  const ty = h / 2 - (rows * rh) / 2;
  const active = Math.floor(t * 1.4) % rows;
  for (let r = 0; r < rows; r += 1)
    for (let c = 0; c < cols; c += 1) {
      const out = c === cols - 1;
      ctx.fillStyle = r === active ? (out ? "rgba(251,191,36,0.32)" : "rgba(34,211,238,0.22)") : out ? "rgba(251,191,36,0.1)" : "rgba(148,163,184,0.07)";
      ctx.fillRect(tx + c * (cw + 3), ty + r * (rh + 3), cw, rh);
    }
  const layers = [2, 5, 5, 2];
  const x0 = tx + cols * (cw + 3) + w * 0.12;
  const x1 = w * 0.9;
  const nodes = layers.map((n, l) => Array.from({ length: n }, (_, i) => ({ x: x0 + ((x1 - x0) * l) / (layers.length - 1), y: h / 2 + (i - (n - 1) / 2) * Math.min(28, (h * 0.75) / n) })));
  const phase = (t * 1.4) % 1;
  for (let l = 0; l < layers.length - 1; l += 1)
    for (const a of nodes[l])
      for (const b of nodes[l + 1]) {
        const lit = Math.max(0, 1 - Math.abs(phase * (layers.length - 1) - l - 0.5) * 2);
        ctx.strokeStyle = `rgba(139,123,255,${0.08 + lit * 0.35})`;
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();
      }
  ctx.strokeStyle = "rgba(34,211,238,0.35)";
  ctx.setLineDash([3, 4]);
  ctx.beginPath();
  ctx.moveTo(tx + cols * (cw + 3) + 4, ty + active * (rh + 3) + rh / 2);
  ctx.lineTo(x0 - 8, h / 2);
  ctx.stroke();
  ctx.setLineDash([]);
  nodes.forEach((layer, l) =>
    layer.forEach((n) => {
      ctx.fillStyle = l === 0 ? "rgba(34,211,238,0.3)" : l === layers.length - 1 ? "rgba(251,191,36,0.35)" : "#121726";
      ctx.strokeStyle = l === 0 ? "#22d3ee" : l === layers.length - 1 ? "#fbbf24" : "rgba(139,123,255,0.7)";
      ctx.beginPath();
      ctx.arc(n.x, n.y, 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
    }),
  );
}

export const BuilderPreview = () => <Preview draw={drawBuilder} />;

function drawLibrary(ctx: CanvasRenderingContext2D, w: number, h: number, t: number) {
  // Four kinds of things, with signals travelling between them.
  const nodes = [
    { x: 0.18, y: 0.3, c: "251,191,36" },
    { x: 0.42, y: 0.68, c: "34,211,238" },
    { x: 0.68, y: 0.32, c: "139,123,255" },
    { x: 0.86, y: 0.72, c: "244,114,182" },
  ].map((n) => ({ ...n, x: n.x * w, y: n.y * h }));
  const edges = [
    [0, 1],
    [1, 2],
    [2, 3],
    [1, 3],
    [0, 2],
  ];
  edges.forEach(([a, b], i) => {
    const A = nodes[a];
    const B = nodes[b];
    ctx.strokeStyle = "rgba(148,163,184,0.18)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(A.x, A.y);
    ctx.lineTo(B.x, B.y);
    ctx.stroke();
    const p = (t * 0.45 + i * 0.27) % 1;
    ctx.fillStyle = `rgba(${B.c},0.9)`;
    ctx.beginPath();
    ctx.arc(A.x + (B.x - A.x) * p, A.y + (B.y - A.y) * p, 2.6, 0, Math.PI * 2);
    ctx.fill();
  });
  nodes.forEach((n, i) => {
    const s = Math.min(w, h) * 0.11 * (1 + 0.05 * Math.sin(t * 2 + i));
    ctx.fillStyle = `rgba(${n.c},0.16)`;
    ctx.strokeStyle = `rgba(${n.c},0.7)`;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.roundRect(n.x - s, n.y - s * 0.75, s * 2, s * 1.5, 8);
    ctx.fill();
    ctx.stroke();
  });
}

export const LibraryPreview = () => <Preview draw={drawLibrary} />;

/** A line that learns to bend: a straight neuron turning into two ReLU ramps on V-shaped dots. */
function drawBasics(ctx: CanvasRenderingContext2D, w: number, h: number, t: number) {
  const cx = w / 2;
  const base = h * 0.78;
  const s = Math.min(w, h * 1.6) * 0.16;
  const bend = 0.5 - 0.5 * Math.cos(t * 0.7);
  const curve = (x: number) => Math.abs(x) * bend + 1.2 * (1 - bend);
  const P = (x: number, y: number): [number, number] => [cx + x * s * 1.1, base - y * s];
  ctx.strokeStyle = "rgba(148,163,184,0.18)";
  ctx.beginPath();
  ctx.moveTo(...P(-2.6, 0));
  ctx.lineTo(...P(2.6, 0));
  ctx.stroke();
  for (let i = 0; i <= 12; i += 1) {
    const x = -2.4 + (4.8 * i) / 12;
    const y = Math.abs(x) + 0.12 * Math.sin(i * 7.1);
    ctx.strokeStyle = "rgba(251,113,133,0.55)";
    ctx.beginPath();
    ctx.moveTo(...P(x, y));
    ctx.lineTo(...P(x, curve(x)));
    ctx.stroke();
    ctx.fillStyle = "#e6e9f2";
    ctx.beginPath();
    ctx.arc(...P(x, y), 2.6, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.strokeStyle = "#a99dff";
  ctx.lineWidth = 2.4;
  ctx.shadowColor = "#8b7bff";
  ctx.shadowBlur = 10;
  ctx.beginPath();
  for (let i = 0; i <= 60; i += 1) {
    const x = -2.6 + (5.2 * i) / 60;
    if (i) ctx.lineTo(...P(x, curve(x)));
    else ctx.moveTo(...P(x, curve(x)));
  }
  ctx.stroke();
  ctx.shadowBlur = 0;
  ctx.lineWidth = 1;
}

function drawWorkflow(ctx: CanvasRenderingContext2D, w: number, h: number, t: number) {
  // Components wired output to input, with data pulsing along the wires.
  const boxes = [
    { x: 0.08, y: 0.3, c: "#f472b6", label: "Text" },
    { x: 0.32, y: 0.3, c: "#f472b6", label: "Tokenizer" },
    { x: 0.56, y: 0.18, c: "#8b7bff", label: "Transformer" },
    { x: 0.56, y: 0.62, c: "#22d3ee", label: "World" },
    { x: 0.8, y: 0.42, c: "#fbbf24", label: "Goal" },
  ].map((b) => ({ ...b, X: b.x * w, Y: b.y * h, W: w * 0.17, H: h * 0.2 }));
  const wires: [number, number][] = [
    [0, 1],
    [1, 2],
    [2, 4],
    [3, 4],
  ];
  ctx.lineWidth = 1.6;
  wires.forEach(([a, b], i) => {
    const A = boxes[a];
    const B = boxes[b];
    const x1 = A.X + A.W;
    const y1 = A.Y + A.H / 2;
    const x2 = B.X;
    const y2 = B.Y + B.H / 2;
    ctx.strokeStyle = "rgba(139,123,255,0.45)";
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.bezierCurveTo(x1 + 30, y1, x2 - 30, y2, x2, y2);
    ctx.stroke();
    const k = (t / 1400 + i * 0.27) % 1;
    const u = 1 - k;
    const px = u ** 3 * x1 + 3 * u * u * k * (x1 + 30) + 3 * u * k * k * (x2 - 30) + k ** 3 * x2;
    const py = u ** 3 * y1 + 3 * u * u * k * y1 + 3 * u * k * k * y2 + k ** 3 * y2;
    ctx.fillStyle = "#e6e9f2";
    ctx.beginPath();
    ctx.arc(px, py, 2.6, 0, Math.PI * 2);
    ctx.fill();
  });
  ctx.font = "600 10px Inter Variable, system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  for (const b of boxes) {
    ctx.fillStyle = "#10141e";
    ctx.strokeStyle = b.c;
    ctx.beginPath();
    ctx.roundRect(b.X, b.Y, b.W, b.H, 6);
    ctx.fill();
    ctx.stroke();
    ctx.fillStyle = "#e6e9f2";
    ctx.fillText(b.label, b.X + b.W / 2, b.Y + b.H / 2);
  }
}

export const WorkflowPreview = () => <Preview draw={drawWorkflow} />;
