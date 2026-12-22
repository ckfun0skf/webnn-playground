import type { Weights } from "../../workflow/runtime";

/*
 * The weights applied to the workflow on the canvas, kept between visits. They are large and
 * change only on "Apply", so they live apart from the workflow, packed as base64.
 */

export interface Applied {
  /** Where they come from: "champion of generation 40 · score 21". */
  label: string;
  weights: Weights;
}

const KEY = "webnn-playground/lab-weights";

function pack(data: ArrayLike<number>): string {
  const bytes = new Uint8Array(Float32Array.from(data).buffer);
  let s = "";
  for (let i = 0; i < bytes.length; i += 8192) s += String.fromCharCode(...bytes.subarray(i, i + 8192));
  return btoa(s);
}

const unpack = (s: string) => Array.from(new Float32Array(Uint8Array.from(atob(s), (c) => c.charCodeAt(0)).buffer));

export function saveApplied(a: Applied | null): void {
  try {
    if (!a) return localStorage.removeItem(KEY);
    const w = Object.entries(a.weights).map(([id, list]) => [id, list.map((p) => ({ shape: p.shape, data: pack(p.data) }))]);
    localStorage.setItem(KEY, JSON.stringify({ label: a.label, w }));
  } catch {
    // Too big to keep between visits: they still work until the page closes.
    localStorage.removeItem(KEY);
  }
}

export function loadApplied(): Applied | null {
  try {
    const raw = JSON.parse(localStorage.getItem(KEY) ?? "null") as { label: string; w: [string, { shape: number[]; data: string }[]][] } | null;
    return raw && { label: raw.label, weights: Object.fromEntries(raw.w.map(([id, list]) => [id, list.map((p) => ({ shape: p.shape, data: unpack(p.data) }))])) };
  } catch {
    return null;
  }
}
