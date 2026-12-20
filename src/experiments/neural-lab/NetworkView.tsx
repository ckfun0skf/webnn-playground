import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { Minus, Plus, X } from "lucide-react";
import { activations } from "../../core/nn";
import { features } from "../../data/datasets2d";
import { useCompact } from "../../ui/responsive";
import { CLASS_COLORS, CLASS_RGB, diverging, divergingCss, useSize, type RGB } from "../../ui/canvas";
import { formatNumber, FunctionGlyph, Select, tipProps, useTip } from "../../ui/controls";
import { GRID_RES, runtime, useFrame, useTick } from "./runtime";
import { MAX_LAYERS, MAX_UNITS, useLab } from "./store";
import type { GridTrace, LabConfig, LabSession } from "./engine";


type NodeRef = { kind: "input"; feature: number } | { kind: "hidden"; layer: number; unit: number } | { kind: "output"; unit: number };

const nodeKey = (node: NodeRef) => (node.kind === "input" ? `i${node.feature}` : node.kind === "hidden" ? `h${node.layer}:${node.unit}` : `o${node.unit}`);

const tmp: RGB = [0, 0, 0];

/** Paint one node's response over the input plane into an ImageData buffer. */
function paintNode(img: ImageData, grid: GridTrace, node: NodeRef, task: string, classes: number, activation?: string): void {
  const n = grid.res * grid.res;
  const px = img.data;
  if (node.kind === "output" && task === "classification") {
    const [r, g, b] = CLASS_RGB[node.unit % CLASS_RGB.length];
    for (let i = 0; i < n; i += 1) {
      const p = grid.output[i * classes + node.unit];
      px[i * 4] = 17 + (r - 17) * p;
      px[i * 4 + 1] = 21 + (g - 21) * p;
      px[i * 4 + 2] = 32 + (b - 32) * p;
      px[i * 4 + 3] = 255;
    }
    return;
  }
  let values: ArrayLike<number>;
  let stride = 1;
  let offset = 0;
  if (node.kind === "input") values = grid.inputs[node.feature];
  else if (node.kind === "output") values = grid.output;
  else {
    values = grid.hidden[node.layer];
    stride = values.length / n;
    offset = node.unit;
  }
  let scale = 1;
  let shift = 0;
  if (activation === "sigmoid") {
    scale = 2;
    shift = -1;
  } else if (activation !== "tanh" && node.kind !== "output") {
    let m = 1e-6;
    for (let i = 0; i < n; i += 1) m = Math.max(m, Math.abs(values[i * stride + offset]));
    scale = 1 / m;
  }
  for (let i = 0; i < n; i += 1) {
    diverging(values[i * stride + offset] * scale + shift, tmp);
    px[i * 4] = tmp[0];
    px[i * 4 + 1] = tmp[1];
    px[i * 4 + 2] = tmp[2];
    px[i * 4 + 3] = 255;
  }
}

/**
 * Paint a node as the view lists it (inputs by their place in the full feature list) for the live
 * session. Nodes the session does not have yet (it is rebuilt after the config changes) are skipped.
 */
function drawNode(ctx: CanvasRenderingContext2D, g: GridTrace, s: LabSession, node: NodeRef): void {
  const img = ctx.createImageData(g.res, g.res);
  if (node.kind === "input") {
    const feature = features.list()[node.feature];
    const idx = s.config.features.indexOf(feature.id);
    if (idx >= 0 && g.inputs[idx]) paintNode(img, g, { kind: "input", feature: idx }, s.task, s.outputs);
    else {
      // Inactive feature: compute its own map directly.
      for (let r = 0; r < g.res; r += 1)
        for (let c = 0; c < g.res; c += 1) {
          const x = -6 + ((c + 0.5) / g.res) * 12;
          const y = 6 - ((r + 0.5) / g.res) * 12;
          diverging(feature.f(x, y), tmp);
          const i = (r * g.res + c) * 4;
          img.data[i] = tmp[0];
          img.data[i + 1] = tmp[1];
          img.data[i + 2] = tmp[2];
          img.data[i + 3] = 255;
        }
    }
  } else if (node.kind === "hidden") {
    const layer = s.config.hidden[node.layer];
    if (!layer || !g.hidden[node.layer] || node.unit >= layer.units) return;
    paintNode(img, g, node, s.task, s.outputs, layer.activation);
  } else {
    if (node.unit >= s.outputs) return;
    paintNode(img, g, node, s.task, s.outputs);
  }
  ctx.putImageData(img, 0, 0);
}

/** Whether a session was built from this architecture (it lags one render behind a config change). */
function sameArchitecture(a: LabConfig, b: LabConfig): boolean {
  return (
    a.features.join() === b.features.join() &&
    a.hidden.length === b.hidden.length &&
    a.hidden.every((h, i) => h.units === b.hidden[i].units)
  );
}

function NodePreview({ node }: { node: NodeRef }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const s = runtime.session;
    const g = runtime.grid;
    const c = ref.current;
    if (!s || !g || !c) return;
    drawNode(c.getContext("2d")!, g, s, node);
  }, [node]);
  return <canvas ref={ref} width={GRID_RES} height={GRID_RES} style={{ width: 132, height: 132, borderRadius: 8, imageRendering: "auto", display: "block" }} />;
}

const CARD_W = 208;

/** Tap card for a node on phones: what it is, its picture, and what it can do. */
function NodeCard({
  info,
  node,
  x,
  y,
  size,
  width,
  height,
  onAction,
  onClose,
}: {
  info: { title: string; hint: string; action?: string; extra?: string };
  node: NodeRef;
  x: number;
  y: number;
  size: number;
  width: number;
  height: number;
  onAction(): void;
  onClose(): void;
}) {
  const right = x + size + 8;
  const left = right + CARD_W <= width - 4 ? right : Math.max(4, x - CARD_W - 8);
  const card = useRef<HTMLDivElement>(null);
  const [cardHeight, setCardHeight] = useState(290);
  useLayoutEffect(() => {
    if (card.current) setCardHeight(card.current.offsetHeight);
  }, [info.title, info.action]);
  const top = Math.max(4, Math.min(y - 8, height - cardHeight - 4));
  return (
    <>
      <div className="node-card-scrim" onClick={onClose} />
      <div ref={card} className="node-card" role="dialog" aria-label={info.title} style={{ left, top, width: CARD_W }}>
        <div className="node-card-head">
          <b>{info.title}</b>
          <button className="icon-btn sm" aria-label="Close" onClick={onClose}>
            <X size={14} />
          </button>
        </div>
        <span>{info.hint}</span>
        <NodePreview node={node} />
        {info.extra && <span className="muted mono">{info.extra}</span>}
        {info.action && (
          <button className="btn sm" onClick={onAction}>
            {info.action}
          </button>
        )}
      </div>
    </>
  );
}

export function NetworkView() {
  useTick();
  const [wrap, size] = useSize<HTMLDivElement>();
  const config = useLab((s) => s.config);
  const running = useLab((s) => s.running);
  const setConfig = useLab((s) => s.set);
  const canvases = useRef(new Map<string, { el: HTMLCanvasElement; node: NodeRef }>());
  const live = runtime.session;
  // Until the session is rebuilt for a new config, draw no weights from the old one.
  const session = live && sameArchitecture(live.config, config) ? live : null;
  const task = live?.task ?? "classification";
  const outputs = live?.outputs ?? 2;

  // On phones the architecture is edited in the Setup view; the canvas only shows the network.
  const compact = useCompact();
  const allFeatures = features.list();
  const W = size.width;
  const H = size.height;
  const addSlot = !compact && config.hidden.length < MAX_LAYERS ? 1 : 0;
  const nCols = config.hidden.length + 2;
  const left = compact ? 50 : 46;
  const top = compact ? 30 : 64;
  const maxNodes = Math.max(features.list().length, ...config.hidden.map((h) => h.units), outputs);
  // Node size is bounded by the height and by the room between columns.
  const nodeSize = (gapBetween: number) => Math.max(compact ? 18 : 22, Math.min(46, (H - top - 20) / maxNodes - 8, gapBetween * 0.58));
  const columnsSpan = (right: number) => (W - left - right) / Math.max(1, nCols - 1 + addSlot * 0.5);
  // Compact: leave exactly one node's width (plus a margin) to the right of the output column.
  const spacing = compact ? columnsSpan(nodeSize(columnsSpan(40)) + 8) : columnsSpan(64);
  // Short headers when columns are close together.
  const short = spacing < 84;

  const columns: { header: string; nodes: NodeRef[] }[] = [
    { header: short ? "In" : "Features", nodes: allFeatures.map((_, i) => ({ kind: "input", feature: i }) as NodeRef) },
    ...config.hidden.map((h, l) => ({
      header: short ? `L${l + 1}` : `Layer ${l + 1}`,
      nodes: Array.from({ length: h.units }, (_, u) => ({ kind: "hidden", layer: l, unit: u }) as NodeRef),
    })),
    { header: short || compact ? "Out" : "Output", nodes: Array.from({ length: outputs }, (_, u) => ({ kind: "output", unit: u }) as NodeRef) },
  ];

  const S = nodeSize(spacing);
  const gap = Math.min(10, S * 0.25);
  const colX = (i: number) => left + i * spacing;
  const nodeY = (col: number, j: number) => {
    const n = columns[col].nodes.length;
    const total = n * S + (n - 1) * gap;
    return top + (H - top - total) / 2 + j * (S + gap);
  };

  const activeFeature = (i: number) => config.features.indexOf(allFeatures[i].id);

  // Draw node heatmaps every frame.
  useFrame(() => {
    const g = runtime.grid;
    const s = runtime.session;
    if (!g || !s) return;
    for (const { el, node } of canvases.current.values()) drawNode(el.getContext("2d")!, g, s, node);
  }, [config, W, H, outputs]);

  // Edges
  const edges: { key: string; d: string; w: number; grad: number; from: string; to: string; dead: boolean }[] = [];
  let maxW = 1e-6;
  if (session && W > 0) {
    const sources: { col: number; j: number; featureIdx: number }[][] = columns.map((c, ci) =>
      c.nodes.map((_, j) => ({ col: ci, j, featureIdx: ci === 0 ? activeFeature(j) : j })),
    );
    let sumAbs = 0;
    let count = 0;
    session.dense.forEach((d) => d.weight.data.forEach((v) => {
      sumAbs += Math.abs(v);
      count += 1;
    }));
    maxW = Math.max(1e-6, (sumAbs / Math.max(1, count)) * 2.2);
    for (let l = 0; l < session.dense.length; l += 1) {
      const d = session.dense[l];
      const out = d.outFeatures;
      const from = sources[l].filter((s) => s.featureIdx >= 0);
      for (const src of from) {
        for (let j = 0; j < out; j += 1) {
          const w = d.weight.data[src.featureIdx * out + j];
          const grad = d.weight.grad ? d.weight.grad[src.featureIdx * out + j] : 0;
          const x1 = colX(l) + S;
          const y1 = nodeY(l, src.j) + S / 2;
          const x2 = colX(l + 1);
          const y2 = nodeY(l + 1, j) + S / 2;
          const mx = (x1 + x2) / 2;
          const dead = l > 0 && session.isAblated(l - 1, src.featureIdx);
          edges.push({
            key: `${l}:${src.j}:${j}`,
            d: `M${x1},${y1} C${mx},${y1} ${mx},${y2} ${x2},${y2}`,
            w,
            grad,
            from: l === 0 ? allFeatures[src.j].label : `L${l}·n${src.j + 1}`,
            to: l + 1 === columns.length - 1 ? `out ${j + 1}` : `L${l + 1}·n${j + 1}`,
            dead,
          });
        }
      }
    }
  }

  const updateHidden = (l: number, patch: Partial<{ units: number; activation: string }>) => {
    setConfig({ hidden: config.hidden.map((h, i) => (i === l ? { ...h, ...patch } : h)) }, true);
  };

  /** Feed an input in or out, or switch a neuron off or back on. */
  const toggle = (node: NodeRef) => {
    if (node.kind === "input") {
      const id = allFeatures[node.feature].id;
      const next = config.features.includes(id) ? config.features.filter((f) => f !== id) : [...config.features, id];
      if (next.length) setConfig({ features: allFeatures.map((f) => f.id).filter((f) => next.includes(f)) }, true);
    } else if (node.kind === "hidden" && session) {
      session.toggleAblation(node.layer, node.unit);
      runtime.refresh();
    }
  };

  /** What a node is, and what tapping or clicking it does. */
  const nodeInfo = (node: NodeRef): { title: string; hint: string; action?: string; extra?: string } => {
    if (node.kind === "input") {
      const f = allFeatures[node.feature];
      const on = activeFeature(node.feature) >= 0;
      return { title: f.label, hint: f.hint, action: on ? (config.features.length > 1 ? "Stop feeding it in" : undefined) : "Feed it in" };
    }
    if (node.kind === "hidden") {
      const off = !!session?.isAblated(node.layer, node.unit);
      return {
        title: `Layer ${node.layer + 1} · neuron ${node.unit + 1}`,
        hint: "Fires where its picture is blue, stays low where it is orange.",
        extra: session ? `bias ${formatNumber(session.dense[node.layer].bias?.data[node.unit] ?? 0)}` : undefined,
        action: session ? (off ? "Switch back on" : "Switch off") : undefined,
      };
    }
    return task === "classification"
      ? { title: `Class ${node.unit + 1}`, hint: "How sure the network is that a dot here has this color." }
      : { title: "Prediction", hint: "The network’s answer for every spot on the plane." };
  };

  const nodeTip = (node: NodeRef) => {
    const info = nodeInfo(node);
    return (
      <div style={{ display: "grid", gap: 6, maxWidth: 190 }}>
        <b>{info.title}</b>
        <span>{info.hint}</span>
        <NodePreview node={node} />
        {(info.extra || info.action) && <span className="muted">{[info.extra, info.action && `Click: ${info.action.toLowerCase()}`].filter(Boolean).join(" · ")}</span>}
      </div>
    );
  };

  // Phones have no hover: a tap opens a card that explains the node, with its action as a button.
  const [picked, setPicked] = useState<{ node: NodeRef; ci: number; j: number } | null>(null);
  useEffect(() => setPicked(null), [config, compact]);

  return (
    <div ref={wrap} className="netview">
      {W > 0 && (
        <svg className="netview-svg" width={W} height={H}>
          {edges.map((e) => {
            const mag = Math.min(1, Math.abs(e.w) / maxW);
            return (
              <g key={e.key}>
                <path
                  d={e.d}
                  className="edge"
                  stroke={e.dead ? "rgba(148,163,184,0.15)" : divergingCss(Math.sign(e.w) * (0.35 + 0.65 * Math.sqrt(mag)), 0.3 + 0.7 * Math.sqrt(mag))}
                  strokeWidth={0.7 + 4 * Math.sqrt(mag)}
                  strokeDasharray={e.dead ? "2 4" : undefined}
                />
                {running && !e.dead && mag > 0.15 && (
                  <path d={e.d} className="pulse" strokeWidth={1 + 1.6 * Math.sqrt(mag)} style={{ animationDuration: `${Math.max(0.6, 2.4 - mag * 1.8)}s`, opacity: Math.sqrt(mag) }} />
                )}
                <path
                  d={e.d}
                  className="edge-hit"
                  {...tipProps(
                    <div className="mono" style={{ display: "grid", gap: 2 }}>
                      <span className="muted">
                        {e.from} → {e.to}
                      </span>
                      <span>
                        w = <b style={{ color: divergingCss(e.w / maxW) }}>{formatNumber(e.w)}</b>
                      </span>
                      <span className="muted">∂L/∂w = {formatNumber(e.grad)}</span>
                    </div>,
                  )}
                />
              </g>
            );
          })}
        </svg>
      )}

      {W > 0 &&
        columns.map((col, ci) => {
          const isHidden = ci > 0 && ci < columns.length - 1;
          const l = ci - 1;
          return (
            <div key={`col-${ci}`}>
              <div className="col-head" style={{ left: colX(ci) + S / 2, top: compact ? 8 : 6, width: Math.min(120, spacing - 10) }}>
                <span className="col-title">{col.header}</span>
                {isHidden && !compact && (
                  <div className="col-controls">
                    <button className="icon-btn sm" disabled={config.hidden[l].units <= 1} onClick={() => updateHidden(l, { units: config.hidden[l].units - 1 })} {...tipProps("Remove neuron")}>
                      <Minus size={12} />
                    </button>
                    <span className="mono">{config.hidden[l].units}</span>
                    <button className="icon-btn sm" disabled={config.hidden[l].units >= MAX_UNITS} onClick={() => updateHidden(l, { units: config.hidden[l].units + 1 })} {...tipProps("Add neuron")}>
                      <Plus size={12} />
                    </button>
                    <button className="icon-btn sm" onClick={() => setConfig({ hidden: config.hidden.filter((_, i) => i !== l) }, true)} {...tipProps("Remove layer")}>
                      <X size={12} />
                    </button>
                  </div>
                )}
                {isHidden && !compact && (
                  <div className={`col-act ${spacing < 96 ? "narrow" : ""}`}>
                    <Select
                      compact
                      value={config.hidden[l].activation}
                      onChange={(v) => updateHidden(l, { activation: v })}
                      options={activations.list().map((a) => ({
                        value: a.id,
                        label: a.label,
                        hint: a.formula,
                        preview: <FunctionGlyph f={a.f} size={18} />,
                      }))}
                    />
                  </div>
                )}
              </div>
              {col.nodes.map((node, j) => {
                const key = nodeKey(node);
                const inactive = node.kind === "input" && activeFeature(node.feature) < 0;
                const ablated = node.kind === "hidden" && session?.isAblated(node.layer, node.unit);
                return (
                  <button
                    key={key}
                    className={`neuron ${node.kind} ${inactive ? "inactive" : ""} ${ablated ? "ablated" : ""}`}
                    style={{
                      left: colX(ci),
                      top: nodeY(ci, j),
                      width: S,
                      height: S,
                      ...(node.kind === "output" && task === "classification" ? { "--ring": CLASS_COLORS[node.unit % 4] } : {}),
                    } as React.CSSProperties}
                    aria-label={nodeInfo(node).title}
                    {...(compact ? {} : tipProps(nodeTip(node)))}
                    onClick={() => {
                      useTip.getState().hide();
                      if (compact) setPicked((p) => (p && nodeKey(p.node) === key ? null : { node, ci, j }));
                      else toggle(node);
                    }}
                  >
                    <canvas
                      width={GRID_RES}
                      height={GRID_RES}
                      ref={(el) => {
                        if (el) canvases.current.set(key, { el, node });
                        else canvases.current.delete(key);
                      }}
                    />
                    {node.kind === "input" && <span className="neuron-label">{allFeatures[node.feature].label}</span>}
                    {ablated && <X className="ablated-x" size={S * 0.7} />}
                  </button>
                );
              })}
            </div>
          );
        })}

      {picked && W > 0 && (
        <NodeCard
          info={nodeInfo(picked.node)}
          node={picked.node}
          x={colX(picked.ci)}
          y={nodeY(picked.ci, picked.j)}
          size={S}
          width={W}
          height={H}
          onAction={() => {
            toggle(picked.node);
            setPicked(null);
          }}
          onClose={() => setPicked(null)}
        />
      )}

      {W > 0 && addSlot > 0 && (
        <button
          className="add-layer"
          style={{ left: (colX(columns.length - 2) + colX(columns.length - 1)) / 2 + S / 2 - 15, top: H / 2 - 15 }}
          onClick={() => setConfig({ hidden: [...config.hidden, { units: 4, activation: config.hidden.at(-1)?.activation ?? "tanh" }] }, true)}
          {...tipProps("Add hidden layer")}
        >
          <Plus size={16} />
        </button>
      )}
    </div>
  );
}
