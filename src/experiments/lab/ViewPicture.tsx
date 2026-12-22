import { useEffect, useRef } from "react";
import { EnvironmentView } from "../evolution/EnvironmentView";
import type { View, ViewColor, ViewShape } from "../../workflow/sdk";

/*
 * Draws the pictures components make of themselves (`view` in the SDK): small on a component's
 * card, bigger in its settings. The pictures are plain data made in the worker, beside the
 * component's code, so a component can show anything without running code on the page.
 */

type Size = "card" | "full";

const POS = [251, 146, 60];
const NEG = [56, 189, 248];

/** −1…1 as a colour: blue below zero, orange above, fading out towards zero. */
export function valueColor(v: number): string {
  if (!Number.isFinite(v)) return "rgba(148,163,184,0.3)";
  const c = v >= 0 ? POS : NEG;
  const a = Math.min(1, Math.abs(v));
  return `rgba(${c[0]},${c[1]},${c[2]},${(0.12 + 0.88 * a).toFixed(3)})`;
}

const paint = (c: ViewColor | undefined, fallback: string) => (c === undefined ? fallback : typeof c === "number" ? valueColor(c) : c);

const maxAbs = (xs: ArrayLike<number>) => {
  let m = 0;
  for (let i = 0; i < xs.length; i += 1) m = Math.max(m, Math.abs(xs[i]));
  return m || 1;
};

/** Up to `m` indices out of `n`, evenly spread, first and last included. */
const spread = (n: number, m: number) => (n <= m ? Array.from({ length: n }, (_, i) => i) : Array.from({ length: m }, (_, k) => Math.round((k * (n - 1)) / (m - 1))));

export function ViewPicture({ view, size }: { view: View; size: Size }) {
  const body =
    view.kind === "network" ? (
      <NetworkView view={view} size={size} />
    ) : view.kind === "heatmap" ? (
      <Pixels width={view.cols} height={view.rows} values={view.values} signed size={size} />
    ) : view.kind === "image" ? (
      <Pixels width={view.width} height={view.height} values={view.values} size={size} />
    ) : view.kind === "bars" ? (
      <Bars view={view} size={size} />
    ) : view.kind === "game" ? (
      <div className="wf-game">
        <EnvironmentView view={view.frame} compact={size === "card"} />
      </div>
    ) : (
      <Drawing view={view} />
    );
  if (size === "card") return <div className={`wf-view card ${view.kind}`}>{body}</div>;
  return (
    <figure className={`wf-view full ${view.kind}`}>
      {view.title && <figcaption>{view.title}</figcaption>}
      {body}
      {view.kind === "heatmap" && (view.rowLabels || view.colLabels) && (
        <small className="wf-view-axes">
          {view.rowLabels && `rows: ${view.rowLabels.slice(0, 6).join(", ")}${view.rowLabels.length > 6 ? "…" : ""}`}
          {view.rowLabels && view.colLabels && " · "}
          {view.colLabels && `columns: ${view.colLabels.slice(0, 6).join(", ")}${view.colLabels.length > 6 ? "…" : ""}`}
        </small>
      )}
    </figure>
  );
}

/* Network ----------------------------------------------------------------- */

function NetworkView({ view, size }: { view: Extract<View, { kind: "network" }>; size: Size }) {
  const card = size === "card";
  const W = 300;
  const H = card ? 100 : 210;
  const pad = card ? 12 : 18;
  const most = card ? 8 : 14;
  const r = card ? 5 : 6;
  const n = view.layers.length;
  const cols = view.layers.map((count, c) => {
    const shown = spread(count, most);
    const x = n === 1 ? W / 2 : pad + (c * (W - 2 * pad)) / (n - 1);
    const gap = shown.length > 1 ? Math.min((H - 2 * pad - (card ? 0 : 14)) / (shown.length - 1), card ? 15 : 24) : 0;
    const mid = card ? H / 2 : (H - 14) / 2;
    const ys = shown.map((_, k) => mid + (k - (shown.length - 1) / 2) * gap);
    const acts = view.activations?.[c];
    const top = acts ? maxAbs(acts) : 1;
    return { count, shown, x, ys, acts, top };
  });

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="wf-net" preserveAspectRatio="xMidYMid meet">
      {cols.slice(0, -1).map((a, c) => {
        const b = cols[c + 1];
        const w = view.weights[c];
        if (!w) return null;
        const pairs: { i: number; j: number; v: number }[] = [];
        for (const i of a.shown) for (const j of b.shown) pairs.push({ i, j, v: w[i * b.count + j] ?? 0 });
        const top = maxAbs(pairs.map((p) => p.v));
        return (
          <g key={c}>
            {pairs.map(({ i, j, v }, k) => {
              const s = Math.abs(v) / top;
              return (
                <line
                  key={k}
                  x1={a.x}
                  y1={a.ys[a.shown.indexOf(i)]}
                  x2={b.x}
                  y2={b.ys[b.shown.indexOf(j)]}
                  style={{ stroke: v >= 0 ? `rgb(${POS})` : `rgb(${NEG})`, strokeOpacity: (card ? 0.12 : 0.05) + 0.8 * s * s, strokeWidth: (card ? 0.8 : 0.6) + (card ? 2 : 2.2) * s }}
                />
              );
            })}
          </g>
        );
      })}
      {cols.map((col, c) => (
        <g key={c}>
          {col.shown.map((i, k) => (
            <circle key={i} cx={col.x} cy={col.ys[k]} r={r} className="wf-net-neuron" style={{ fill: col.acts ? valueColor((col.acts[i] ?? 0) / col.top) : undefined }} />
          ))}
          {col.count > col.shown.length && !card && (
            <text x={col.x} y={col.ys[col.ys.length - 1] + r + 11} className="wf-net-more">
              {col.count}
            </text>
          )}
          {!card && view.labels?.[c] && (
            <text x={col.x} y={H - 2} className="wf-net-label">
              {view.labels[c]}
            </text>
          )}
        </g>
      ))}
    </svg>
  );
}

/* Heatmaps and images ------------------------------------------------------ */

function Pixels({ width, height, values, signed, size }: { width: number; height: number; values: ArrayLike<number>; signed?: boolean; size: Size }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const el = ref.current;
    const ctx = el?.getContext("2d");
    if (!el || !ctx || width < 1 || height < 1) return;
    el.width = width;
    el.height = height;
    const img = ctx.createImageData(width, height);
    const top = signed ? maxAbs(values) : 1;
    for (let p = 0; p < width * height; p += 1) {
      const v = values[p] ?? 0;
      let rgb: number[];
      if (signed) {
        const a = Math.min(1, Math.abs(v) / top);
        const c = v >= 0 ? POS : NEG;
        rgb = [18 + (c[0] - 18) * a, 22 + (c[1] - 22) * a, 34 + (c[2] - 34) * a];
      } else {
        const g = Math.round(255 * Math.min(1, Math.max(0, v)));
        rgb = [g, g, g];
      }
      img.data.set([rgb[0], rgb[1], rgb[2], 255], p * 4);
    }
    ctx.putImageData(img, 0, 0);
  }, [width, height, values, signed]);
  return <canvas ref={ref} className="wf-pixels" style={{ aspectRatio: `${width} / ${height}`, height: signed ? undefined : size === "card" ? 80 : 200, maxHeight: size === "card" ? 84 : 240 }} />;
}

/* Bars --------------------------------------------------------------------- */

function Bars({ view, size }: { view: Extract<View, { kind: "bars" }>; size: Size }) {
  const card = size === "card";
  const n = Math.min(view.values.length, 64);
  const W = 300;
  const labelled = !card && !!view.labels && n <= 16;
  const H = card ? 70 : labelled ? 150 : 120;
  const plotH = labelled ? H - 22 : H - 4;
  const values = Array.from({ length: n }, (_, i) => view.values[i] ?? 0);
  const top = maxAbs(values);
  const signed = values.some((v) => v < 0);
  const base = signed ? plotH / 2 : plotH;
  // Few bars stay slim, centred, rather than filling the width.
  const bw = Math.min(W / Math.max(n, 1), card ? 44 : 56);
  const left = (W - bw * n) / 2;
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="wf-bars" preserveAspectRatio={n > 12 ? "none" : "xMidYMid meet"}>
      {signed && <line x1={0} x2={W} y1={base} y2={base} className="wf-bars-axis" />}
      {values.map((v, i) => {
        const h = (Math.abs(v) / top) * (signed ? plotH / 2 - 2 : plotH - 4);
        return (
          <rect
            key={i}
            x={left + i * bw + bw * 0.14}
            width={bw * 0.72}
            y={v >= 0 ? base - h : base}
            height={Math.max(h, 0.8)}
            rx={Math.min(3, bw * 0.15)}
            className={i === view.highlight ? "on" : ""}
            style={{ fill: i === view.highlight ? undefined : valueColor((v / top) * 0.85) }}
          />
        );
      })}
      {labelled &&
        values.map((_, i) => (
          <text key={i} x={left + i * bw + bw / 2} y={H - 6} className={`wf-bars-label ${i === view.highlight ? "on" : ""}`}>
            {String(view.labels![i] ?? "").slice(0, 8)}
          </text>
        ))}
    </svg>
  );
}

/* Drawings ----------------------------------------------------------------- */

function Drawing({ view }: { view: Extract<View, { kind: "drawing" }> }) {
  return (
    <svg viewBox={`0 0 ${view.width} ${view.height}`} className="wf-drawing">
      {view.shapes.slice(0, 4000).map((s, i) => (
        <DrawnShape key={i} s={s} />
      ))}
    </svg>
  );
}

function DrawnShape({ s }: { s: ViewShape }) {
  if (s.type === "circle") return <circle cx={s.x} cy={s.y} r={s.r} style={{ fill: paint(s.fill, "none"), stroke: paint(s.stroke, "none"), strokeWidth: s.width ?? 1, opacity: s.opacity }} />;
  if (s.type === "line") return <line x1={s.x1} y1={s.y1} x2={s.x2} y2={s.y2} style={{ stroke: paint(s.stroke, "var(--text-3)"), strokeWidth: s.width ?? 1, opacity: s.opacity }} />;
  if (s.type === "rect") return <rect x={s.x} y={s.y} width={s.w} height={s.h} rx={s.radius} style={{ fill: paint(s.fill, "none"), stroke: paint(s.stroke, "none"), opacity: s.opacity }} />;
  if (s.type === "text")
    return (
      <text x={s.x} y={s.y} style={{ fill: paint(s.fill, "var(--text-2)"), fontSize: s.size ?? 12 }} textAnchor={s.anchor ?? "start"}>
        {s.text}
      </text>
    );
  return null;
}
