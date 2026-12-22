import { forwardRef, useCallback, useEffect, useImperativeHandle, useLayoutEffect, useRef, useState } from "react";
import { Lock, Maximize, Minus, Plus, TriangleAlert, X } from "lucide-react";
import { formatNumber } from "../../ui/controls";
import { wireProblem, type NodeDoc, type PortRef } from "../../workflow/graph";
import { PORT_TYPES, type PortType, type PropDef, type PropValue } from "../../workflow/sdk";
import { shapeOf, useLab } from "./store";
import { ViewPicture } from "./ViewPicture";

/*
 * The workflow canvas. Drag the background to look around; pinch, Ctrl + wheel or the buttons to
 * zoom. Drag a component by its title; drag from an output (right) to an input (left) to wire
 * them — inputs that can take it light up — or tap one, then the other. Tap a wire to remove it.
 */

export const NODE_W = 212;
const HEAD = 34;
const ROW = 24;
const ZOOM = { min: 0.3, max: 2 };

/** Where the plane sits in the view: shifted by x, y (screen pixels), then scaled by k. */
interface View {
  x: number;
  y: number;
  k: number;
}

const clampK = (k: number) => Math.min(ZOOM.max, Math.max(ZOOM.min, k));

export const CATEGORY_COLORS: Record<string, string> = {
  data: "#34d399",
  text: "#f472b6",
  network: "#8b7bff",
  goal: "#fbbf24",
  world: "#22d3ee",
  custom: "#fb923c",
};

/** A setting's value as the card shows it. */
function showValue(def: PropDef, value: PropValue): React.ReactNode {
  if (def.kind === "boolean") return value ? "on" : "off";
  if (def.kind === "select") return def.options.find((o) => o.value === value)?.label ?? String(value);
  if (def.kind === "color") return <i className="wf-swatch" style={{ background: String(value) }} />;
  if (def.kind === "number") return formatNumber(Number(value));
  return String(value);
}

const portY = (node: NodeDoc, i: number) => node.y + HEAD + 6 + i * ROW + ROW / 2;

export interface CanvasHandle {
  /** Where a new component should go: the middle of what's in view. */
  center(): { x: number; y: number };
  /** The point on the plane under a point on the screen, or null when it's outside the canvas. */
  dropAt(clientX: number, clientY: number): { x: number; y: number } | null;
  /** Moves the view so a component sits in the top `share` of the canvas (above a sheet). */
  reveal(id: string, share: number): void;
}

interface Pending {
  from: PortRef;
  type: PortType;
  x: number;
  y: number;
}

export const Canvas = forwardRef<CanvasHandle>(function Canvas(_props, ref) {
  const { flow, shapes, report, selected, select, moveNode, connect, disconnect, views, training, replay } = useLab();
  const scroller = useRef<HTMLDivElement>(null);
  const [view, setViewState] = useState<View>({ x: 0, y: 0, k: 1 });
  const viewRef = useRef(view);
  const setView = useCallback((v: View) => {
    viewRef.current = v;
    setViewState(v);
  }, []);
  const [pending, setPending] = useState<Pending | null>(null);
  const [wireOn, setWireOn] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const lookup = (t: string) => shapeOf(t, shapes);
  /** Fingers on the canvas, for pinching. While two are down, other drags stand still. */
  const touches = useRef(new Map<number, { x: number; y: number }>());
  const pinching = useRef(false);

  /** Zoom by `factor` around a point on the screen, which stays where it is. */
  const zoomAt = useCallback(
    (factor: number, clientX?: number, clientY?: number) => {
      const el = scroller.current;
      if (!el) return;
      const r = el.getBoundingClientRect();
      const px = (clientX ?? r.left + r.width / 2) - r.left;
      const py = (clientY ?? r.top + r.height / 2) - r.top;
      const v = viewRef.current;
      const k = clampK(v.k * factor);
      setView({ k, x: px - ((px - v.x) * k) / v.k, y: py - ((py - v.y) * k) / v.k });
    },
    [setView],
  );

  /** Fit every component in view (never zooming in past 100%, nor out past `floor`). */
  const fit = useCallback((floor = ZOOM.min) => {
    const el = scroller.current;
    const nodes = useLab.getState().flow.nodes;
    if (!el || !el.clientWidth) return;
    if (!nodes.length) return setView({ x: 0, y: 0, k: 1 });
    const x0 = Math.min(...nodes.map((n) => n.x)) - 30;
    const y0 = Math.min(...nodes.map((n) => n.y)) - 30;
    const x1 = Math.max(...nodes.map((n) => n.x + NODE_W)) + 30;
    // Cards grow once their pictures arrive, so leave room for one.
    const tall = (id: string) => Math.max(230, el.querySelector<HTMLElement>(`[data-node="${id}"]`)?.offsetHeight ?? 0);
    const y1 = Math.max(...nodes.map((n) => n.y + tall(n.id))) + 30;
    const k = clampK(Math.max(floor, Math.min(1, el.clientWidth / (x1 - x0), el.clientHeight / (y1 - y0))));
    setView({ k, x: (el.clientWidth - (x1 - x0) * k) / 2 - x0 * k, y: Math.max(0, (el.clientHeight - (y1 - y0) * k) / 2) - y0 * k });
  }, [setView]);

  // Fit when the canvas opens and whenever a different workflow is loaded. On a phone, stay
  // readable: half size at least, the rest a pinch or a drag away.
  const opened = useLab((x) => x.opened);
  useLayoutEffect(() => fit(0.5), [opened, fit]);

  const toPlane = (clientX: number, clientY: number) => {
    const r = scroller.current!.getBoundingClientRect();
    const v = viewRef.current;
    return { x: (clientX - r.left - v.x) / v.k, y: (clientY - r.top - v.y) / v.k };
  };

  useImperativeHandle(ref, () => ({
    center() {
      // The middle of the view, moved down past any component already there.
      const s = scroller.current!;
      const v = viewRef.current;
      const x = (s.clientWidth / 2 - v.x) / v.k - NODE_W / 2;
      let y = (s.clientHeight * 0.3 - v.y) / v.k;
      const clash = (yy: number) => flow.nodes.some((n) => Math.abs(n.x - x) < NODE_W + 16 && Math.abs(n.y - yy) < 130);
      for (let i = 0; i < 30 && clash(y); i++) y += 40;
      return { x: Math.round(x), y: Math.round(y) };
    },
    reveal(id, share) {
      const el = scroller.current;
      const n = useLab.getState().flow.nodes.find((x) => x.id === id);
      if (!el || !n) return;
      const v = viewRef.current;
      const top = n.y * v.k + v.y;
      const left = n.x * v.k + v.x;
      const room = el.clientHeight * share;
      const w = NODE_W * v.k;
      const inX = left >= 8 && left + w <= el.clientWidth - 8;
      const inY = top >= 8 && top + 120 * v.k <= room;
      if (inX && inY) return;
      setView({ ...v, x: inX ? v.x : el.clientWidth / 2 - (n.x + NODE_W / 2) * v.k, y: inY ? v.y : Math.max(12, room / 2 - 50 * v.k) - n.y * v.k });
    },
    dropAt(clientX, clientY) {
      const r = scroller.current?.getBoundingClientRect();
      if (!r || clientX < r.left || clientX > r.right || clientY < r.top || clientY > r.bottom) return null;
      const p = toPlane(clientX, clientY);
      return { x: Math.round(p.x - NODE_W / 2), y: Math.round(p.y - HEAD / 2) };
    },
  }));

  // When the canvas changes size (the panel below it grows), what was in the middle stays there.
  useEffect(() => {
    const el = scroller.current!;
    let last = { w: el.clientWidth, h: el.clientHeight };
    const ro = new ResizeObserver(() => {
      const now = { w: el.clientWidth, h: el.clientHeight };
      if (!now.w || !now.h) return;
      if (last.w && last.h && (now.w !== last.w || now.h !== last.h)) {
        const v = viewRef.current;
        setView({ ...v, x: v.x + (now.w - last.w) / 2, y: v.y + (now.h - last.h) / 2 });
      }
      last = now;
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [setView]);

  // The wheel scrolls the view; with Ctrl (or a trackpad pinch) it zooms.
  useEffect(() => {
    const el = scroller.current!;
    const wheel = (e: WheelEvent) => {
      e.preventDefault();
      // A mouse wheel moves in notches, a trackpad pinch in many small steps.
      if (e.ctrlKey || e.metaKey) zoomAt(Math.abs(e.deltaY) >= 50 ? (e.deltaY < 0 ? 1.15 : 1 / 1.15) : Math.exp(-e.deltaY * 0.01), e.clientX, e.clientY);
      else {
        const v = viewRef.current;
        setView({ ...v, x: v.x - e.deltaX, y: v.y - e.deltaY });
      }
    };
    el.addEventListener("wheel", wheel, { passive: false });
    return () => el.removeEventListener("wheel", wheel);
  }, [zoomAt, setView]);

  // Two fingers anywhere on the canvas pinch-zoom and pan together.
  const trackTouch = (e: React.PointerEvent) => {
    if (e.pointerType === "mouse") return;
    const map = touches.current;
    map.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (map.size !== 2) return;
    pinching.current = true;
    setPending(null);
    const [a, b] = [...map.values()];
    const start = { d: Math.hypot(a.x - b.x, a.y - b.y) || 1, mx: (a.x + b.x) / 2, my: (a.y + b.y) / 2, v: viewRef.current };
    const r = scroller.current!.getBoundingClientRect();
    const move = (ev: PointerEvent) => {
      if (!map.has(ev.pointerId)) return;
      map.set(ev.pointerId, { x: ev.clientX, y: ev.clientY });
      const [p, q] = [...map.values()];
      if (!p || !q) return;
      const k = clampK((start.v.k * Math.hypot(p.x - q.x, p.y - q.y)) / start.d);
      const mx = (p.x + q.x) / 2 - r.left;
      const my = (p.y + q.y) / 2 - r.top;
      // The plane point that was under the fingers' midpoint stays under it.
      const ox = (start.mx - r.left - start.v.x) / start.v.k;
      const oy = (start.my - r.top - start.v.y) / start.v.k;
      setView({ k, x: mx - ox * k, y: my - oy * k });
    };
    const up = (ev: PointerEvent) => {
      map.delete(ev.pointerId);
      if (map.size > 0) return;
      pinching.current = false;
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
      window.removeEventListener("pointercancel", up);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
    window.addEventListener("pointercancel", up);
  };
  const untrackTouch = (e: React.PointerEvent) => {
    if (!pinching.current) touches.current.delete(e.pointerId);
  };

  // Dragging the background moves the view; a tap on it clears the selection.
  const startPan = (e: React.PointerEvent) => {
    const start = { x: e.clientX, y: e.clientY, v: viewRef.current };
    let moved = false;
    const move = (ev: PointerEvent) => {
      if (ev.pointerId !== e.pointerId || pinching.current) return;
      const dx = ev.clientX - start.x;
      const dy = ev.clientY - start.y;
      if (Math.abs(dx) + Math.abs(dy) > 4) moved = true;
      if (moved) setView({ ...start.v, x: start.v.x + dx, y: start.v.y + dy });
    };
    const up = (ev: PointerEvent) => {
      if (ev.pointerId !== e.pointerId) return;
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
      window.removeEventListener("pointercancel", up);
      if (!moved && !pinching.current) {
        select(null);
        setWireOn(null);
        setPending(null);
      }
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
    window.addEventListener("pointercancel", up);
  };

  useEffect(() => {
    if (!notice) return;
    const t = setTimeout(() => setNotice(null), 2600);
    return () => clearTimeout(t);
  }, [notice]);

  const tryConnect = (from: PortRef, to: PortRef) => {
    const problem = wireProblem(flow, lookup, from, to);
    if (problem) setNotice(problem);
    else connect(from, to);
  };

  // Dragging a wire out of an output port.
  const startWire = (e: React.PointerEvent, from: PortRef, type: PortType) => {
    e.stopPropagation();
    e.preventDefault();
    if (pending && pending.from.node === from.node && pending.from.port === from.port) {
      setPending(null);
      return;
    }
    const p = toPlane(e.clientX, e.clientY);
    setPending({ from, type, ...p });
    let moved = false;
    const move = (ev: PointerEvent) => {
      if (ev.pointerId !== e.pointerId || pinching.current) return;
      moved = true;
      setPending((cur) => (cur ? { ...cur, ...toPlane(ev.clientX, ev.clientY) } : cur));
    };
    const up = (ev: PointerEvent) => {
      if (ev.pointerId !== e.pointerId) return;
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
      window.removeEventListener("pointercancel", up);
      if (pinching.current || ev.type === "pointercancel") return setPending(null);
      if (!moved) return; // a tap: wait for a tap on an input
      const el = document.elementFromPoint(ev.clientX, ev.clientY)?.closest<HTMLElement>("[data-in-node]");
      setPending(null);
      if (el) tryConnect(from, { node: el.dataset.inNode!, port: el.dataset.inPort! });
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
    window.addEventListener("pointercancel", up);
  };

  const tapInput = (to: PortRef) => {
    if (!pending) return;
    setPending(null);
    tryConnect(pending.from, to);
  };

  // Dragging a component by its title.
  const startMove = (e: React.PointerEvent, node: NodeDoc) => {
    if ((e.target as HTMLElement).closest("button")) return;
    e.preventDefault();
    e.stopPropagation();
    const start = { x: e.clientX, y: e.clientY, nx: node.x, ny: node.y };
    let moved = false;
    const move = (ev: PointerEvent) => {
      if (ev.pointerId !== e.pointerId || pinching.current) return;
      const k = viewRef.current.k;
      const dx = (ev.clientX - start.x) / k;
      const dy = (ev.clientY - start.y) / k;
      if (Math.abs(dx) + Math.abs(dy) > 3 / k) moved = true;
      if (moved) moveNode(node.id, Math.round(start.nx + dx), Math.round(start.ny + dy));
    };
    const up = (ev: PointerEvent) => {
      if (ev.pointerId !== e.pointerId) return;
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
      window.removeEventListener("pointercancel", up);
      if (!moved && !pinching.current) select(node.id);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
    window.addEventListener("pointercancel", up);
  };

  const outPos = (ref: PortRef) => {
    const n = flow.nodes.find((x) => x.id === ref.node);
    const i = n ? outputsOf(n).findIndex((p) => p.name === ref.port) : -1;
    return n && i >= 0 ? { x: n.x + NODE_W, y: portY(n, i) } : null;
  };
  const inPos = (ref: PortRef) => {
    const n = flow.nodes.find((x) => x.id === ref.node);
    const s = n && lookup(n.type);
    const i = s ? s.inputs.findIndex((p) => p.name === ref.port) : -1;
    return n && i >= 0 ? { x: n.x, y: portY(n, i) } : null;
  };
  const curve = (a: { x: number; y: number }, b: { x: number; y: number }) => {
    if (b.x < a.x - 8) {
      // A wire that runs backwards (a world reading its network's moves) goes round underneath.
      const below = Math.max(a.y, b.y) + 70;
      return `M${a.x},${a.y} C${a.x + 60},${a.y} ${a.x + 60},${below} ${a.x},${below} L${b.x},${below} C${b.x - 60},${below} ${b.x - 60},${b.y} ${b.x},${b.y}`;
    }
    const dx = Math.max(50, Math.abs(b.x - a.x) * 0.45);
    return `M${a.x},${a.y} C${a.x + dx},${a.y} ${b.x - dx},${b.y} ${b.x},${b.y}`;
  };
  /** Outputs on show: once built, only those it actually gives (a world with a screen has no senses). */
  const outputsOf = (node: NodeDoc) => {
    const s = lookup(node.type);
    const r = report?.nodes[node.id];
    if (!s) return [];
    return r && !r.error && Object.keys(r.outputs).length ? s.outputs.filter((p) => r.outputs[p.name] || flow.wires.some((w) => w.from.node === node.id && w.from.port === p.name)) : s.outputs;
  };

  return (
    <div
      className="wf-canvas"
      ref={scroller}
      style={{ backgroundSize: `${22 * view.k}px ${22 * view.k}px`, backgroundPosition: `${view.x}px ${view.y}px` }}
      onPointerDownCapture={trackTouch}
      onPointerUpCapture={untrackTouch}
      onPointerCancelCapture={untrackTouch}
      onPointerDown={(e) => {
        const t = e.target as Element;
        if (t === e.currentTarget || t.classList.contains("wf-plane") || t.classList.contains("wf-wires")) startPan(e);
      }}
    >
      <div className="wf-plane" style={{ transform: `translate(${view.x}px, ${view.y}px) scale(${view.k})` }}>
        <svg className="wf-wires" width={1} height={1}>
          {flow.wires.map((w) => {
            const a = outPos(w.from);
            const b = inPos(w.to);
            if (!a || !b) return null;
            const fromNode = flow.nodes.find((n) => n.id === w.from.node)!;
            const type = lookup(fromNode.type)?.outputs.find((p) => p.name === w.from.port)?.type ?? "vectors";
            const toNode = flow.nodes.find((n) => n.id === w.to.node)!;
            const loop = lookup(toNode.type)?.inputs.find((p) => p.name === w.to.port)?.loop;
            const d = curve(a, b);
            return (
              <g key={w.id} className={`wf-wire ${wireOn === w.id ? "on" : ""} ${loop ? "loop" : ""}`} onClick={() => setWireOn(wireOn === w.id ? null : w.id)}>
                <path d={d} className="hit" />
                <path d={d} className="line" style={{ stroke: PORT_TYPES[type].color }} />
              </g>
            );
          })}
          {pending && (() => {
            const a = outPos(pending.from);
            return a ? <path className="wf-wire-draft" d={curve(a, pending)} style={{ stroke: PORT_TYPES[pending.type].color }} /> : null;
          })()}
        </svg>

        {wireOn &&
          (() => {
            const w = flow.wires.find((x) => x.id === wireOn);
            const a = w && outPos(w.from);
            const b = w && inPos(w.to);
            if (!w || !a || !b) return null;
            return (
              <button className="icon-btn sm wf-unwire" style={{ left: (a.x + b.x) / 2 - 13, top: (b.x < a.x - 8 ? Math.max(a.y, b.y) + 70 : (a.y + b.y) / 2) - 13 }} aria-label="Remove this wire" title="Remove this wire" onClick={() => { disconnect(w.id); setWireOn(null); }}>
                <X size={13} />
              </button>
            );
          })()}

        {flow.nodes.map((node) => {
          const s = lookup(node.type);
          const r = report?.nodes[node.id];
          const color = CATEGORY_COLORS[s?.category ?? "custom"];
          const outs = outputsOf(node);
          const rows = Math.max(s?.inputs.length ?? 0, outs.length, 1);
          return (
            <div
              key={node.id}
              data-node={node.id}
              className={`wf-node ${selected === node.id ? "selected" : ""} ${r?.error ? "broken" : ""}`}
              style={{ left: node.x, top: node.y, width: NODE_W, "--cat": color } as React.CSSProperties}
            >
              <header className="wf-node-head" onPointerDown={(e) => startMove(e, node)}>
                <i className="wf-node-dot" />
                <b title={node.name ? s?.label : undefined}>{node.name || (s?.label ?? "Missing component")}</b>
                {r && r.weights > 0 && (
                  <span className="wf-weights" title={`${r.weights.toLocaleString()} weights that ${r.learns === "none" ? "stay as they are" : r.learns === "both" ? "learn" : `learn by ${r.learns === "gradient" ? "gradient descent" : "evolution"} only`}`}>
                    {r.learns === "none" && <Lock size={10} />}
                    {formatNumber(r.weights)}
                  </span>
                )}
              </header>
              <div className="wf-ports" style={{ height: rows * ROW + 12 }}>
                {s?.inputs.map((p, i) => {
                  const can = pending && pending.type === p.type && pending.from.node !== node.id;
                  return (
                    <button
                      key={p.name}
                      className={`wf-port in ${pending ? (can ? "can" : "cannot") : ""}`}
                      style={{ top: 6 + i * ROW, "--port": PORT_TYPES[p.type].color } as React.CSSProperties}
                      data-in-node={node.id}
                      data-in-port={p.name}
                      onClick={() => tapInput({ node: node.id, port: p.name })}
                      title={`${PORT_TYPES[p.type].label}${p.loop ? " — read after the network answers" : ""}`}
                    >
                      <i />
                      {p.label ?? p.name}
                    </button>
                  );
                })}
                {outs.map((p, i) => {
                  const live = !r || r.error || r.outputs[p.name];
                  return (
                    <button
                      key={p.name}
                      className={`wf-port out ${pending?.from.node === node.id && pending.from.port === p.name ? "from" : ""} ${live ? "" : "idle"}`}
                      style={{ top: 6 + i * ROW, "--port": PORT_TYPES[p.type].color } as React.CSSProperties}
                      onPointerDown={(e) => startWire(e, { node: node.id, port: p.name }, p.type)}
                      title={`${PORT_TYPES[p.type].label}: drag to an input`}
                    >
                      {p.label ?? p.name}
                      <i />
                    </button>
                  );
                })}
              </div>
              {s && Object.entries(s.props).some(([, d]) => d.card) && (
                <div className="wf-node-attrs" onPointerDown={() => select(node.id)}>
                  {Object.entries(s.props)
                    .filter(([, d]) => d.card)
                    .map(([key, d]) => (
                      <span key={key}>
                        {d.label}
                        <b>{showValue(d, node.props[key] ?? d.default)}</b>
                      </span>
                    ))}
                </div>
              )}
              {(() => {
                const v = views[node.id];
                let first = v && "views" in v ? v.views[0] : undefined;
                // While it trains, the world's card plays the best player's game through.
                if (training && replay && first?.kind === "game") first = { ...first, frame: replay.frame };
                return first && !r?.error ? (
                  <div className="wf-node-view" onPointerDown={() => select(node.id)}>
                    <ViewPicture view={first} size="card" />
                  </div>
                ) : null;
              })()}
              {(r?.error || (r?.info.length ?? 0) > 0) && (
                <div className="wf-node-info" onPointerDown={() => select(node.id)}>
                  {r?.error ? (
                    <span className="wf-node-error">
                      <TriangleAlert size={11} />
                      {r.error}
                    </span>
                  ) : (
                    r!.info.map((line, i) => <span key={i}>{line}</span>)
                  )}
                </div>
              )}
            </div>
          );
        })}
      </div>
      <div className="wf-zoom" onPointerDown={(e) => e.stopPropagation()}>
        <button className="icon-btn sm" aria-label="Zoom out" title="Zoom out" onClick={() => zoomAt(1 / 1.25)} disabled={view.k <= ZOOM.min + 1e-6}>
          <Minus size={14} />
        </button>
        <button className="wf-zoom-level" title="Back to 100%" onClick={() => zoomAt(1 / view.k)}>
          {Math.round(view.k * 100)}%
        </button>
        <button className="icon-btn sm" aria-label="Zoom in" title="Zoom in" onClick={() => zoomAt(1.25)} disabled={view.k >= ZOOM.max - 1e-6}>
          <Plus size={14} />
        </button>
        <button className="icon-btn sm" aria-label="Fit everything in view" title="Fit everything in view" onClick={() => fit()} disabled={!flow.nodes.length}>
          <Maximize size={13} />
        </button>
      </div>
      {training && <div className="wf-badge">In training</div>}
      {notice && <div className="wf-notice">{notice}</div>}
      {pending && <div className="wf-notice soft">Now tap an input that lights up.</div>}
    </div>
  );
});
