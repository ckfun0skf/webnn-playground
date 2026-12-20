import { useCallback, useEffect, useState } from "react";

/**
 * Track an element's CSS size. Returns a callback ref, so elements that mount later
 * (conditional rendering) are observed too.
 */
export function useSize<T extends HTMLElement>() {
  const [el, setEl] = useState<T | null>(null);
  const [size, setSize] = useState({ width: 0, height: 0 });
  useEffect(() => {
    if (!el) return;
    const ro = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect;
      setSize((s) => (s.width === Math.round(width) && s.height === Math.round(height) ? s : { width: Math.round(width), height: Math.round(height) }));
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [el]);
  const ref = useCallback((node: T | null) => setEl(node), []);
  return [ref, size] as const;
}

/** Prepare a HiDPI canvas for drawing in CSS pixels. */
export function setupCanvas(canvas: HTMLCanvasElement, width: number, height: number): CanvasRenderingContext2D {
  const dpr = Math.min(2, window.devicePixelRatio || 1);
  const w = Math.max(1, Math.round(width * dpr));
  const h = Math.max(1, Math.round(height * dpr));
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const ctx = canvas.getContext("2d")!;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);
  return ctx;
}

/* ------------------------------------------------------------------ */
/* Color maps                                                          */
/* ------------------------------------------------------------------ */

export type RGB = [number, number, number];

export function hexToRgb(hex: string): RGB {
  const h = hex.replace("#", "");
  const n = parseInt(h.length === 3 ? h.split("").map((c) => c + c).join("") : h, 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

export const CLASS_COLORS = ["#f59e0b", "#38bdf8", "#f472b6", "#34d399"];
export const CLASS_RGB = CLASS_COLORS.map(hexToRgb);

const NEG: RGB = [245, 158, 11];
const MID: RGB = [17, 21, 32];
const POS: RGB = [56, 189, 248];

/** Diverging map for t ∈ [-1, 1]: amber ← dark → sky. */
export function diverging(t: number, out: RGB = [0, 0, 0]): RGB {
  const c = Math.max(-1, Math.min(1, t));
  const end = c < 0 ? NEG : POS;
  const a = Math.abs(c) ** 0.8;
  out[0] = MID[0] + (end[0] - MID[0]) * a;
  out[1] = MID[1] + (end[1] - MID[1]) * a;
  out[2] = MID[2] + (end[2] - MID[2]) * a;
  return out;
}

export function divergingCss(t: number, alpha = 1): string {
  const [r, g, b] = diverging(t);
  return `rgba(${r | 0},${g | 0},${b | 0},${alpha})`;
}

/** Sequential "plasma-like" map for t ∈ [0, 1]. */
const SEQ: RGB[] = [
  [13, 8, 40],
  [72, 27, 132],
  [139, 123, 255],
  [34, 211, 238],
  [236, 252, 203],
];
export function sequential(t: number, out: RGB = [0, 0, 0]): RGB {
  const c = Math.max(0, Math.min(1, t)) * (SEQ.length - 1);
  const i = Math.min(SEQ.length - 2, Math.floor(c));
  const f = c - i;
  for (let k = 0; k < 3; k += 1) out[k] = SEQ[i][k] + (SEQ[i + 1][k] - SEQ[i][k]) * f;
  return out;
}

export function sequentialCss(t: number): string {
  const [r, g, b] = sequential(t);
  return `rgb(${r | 0},${g | 0},${b | 0})`;
}
