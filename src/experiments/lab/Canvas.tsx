import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from "react";
import { Lock, TriangleAlert, X } from "lucide-react";
import { formatNumber } from "../../ui/controls";
import { wireProblem, type NodeDoc, type PortRef } from "../../workflow/graph";
import { PORT_TYPES, type PortType } from "../../workflow/sdk";
import { shapeOf, useLab } from "./store";

/*
 * The workflow canvas. Drag a component by its title; drag from an output (right) to an input
 * (left) to wire them — inputs that can take it light up — or tap one, then the other. Tap a
 * wire to remove it.
 */

export const NODE_W = 212;
const HEAD = 34;
const ROW = 24;
const PLANE = { width: 2400, height: 1400 };

export const CATEGORY_COLORS: Record<string, string> = {
  data: "#34d399",
  text: "#f472b6",
  network: "#8b7bff",
  goal: "#fbbf24",
  world: "#22d3ee",
  custom: "#fb923c",
};

const portY = (node: NodeDoc, i: number) => node.y + HEAD + 6 + i * ROW + ROW / 2;

export interface CanvasHandle {
  /** Where a new component should go: the middle of what's in view. */
  center(): { x: number; y: number };
}

interface Pending {
  from: PortRef;
  type: PortType;
  x: number;
  y: number;
}

export const Canvas = forwardRef<CanvasHandle>(function Canvas(_props, ref) {
  const { flow, shapes, report, selected, select, moveNode, connect, disconnect } = useLab();
  const scroller = useRef<HTMLDivElement>(null);
  const plane = useRef<HTMLDivElement>(null);
  const [pending, setPending] = useState<Pending | null>(null);
  const [wireOn, setWireOn] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const lookup = (t: string) => shapeOf(t, shapes);

  useImperativeHandle(ref, () => ({
    center() {
      // The middle of the view, moved down past any component already there.
      const s = scroller.current!;
      const x = Math.max(20, s.scrollLeft + s.clientWidth / 2 - NODE_W / 2);
      let y = Math.max(20, s.scrollTop + 30);
      const clash = (yy: number) => flow.nodes.some((n) => Math.abs(n.x - x) < NODE_W + 16 && Math.abs(n.y - yy) < 130);
      while (clash(y) && y < PLANE.height - 160) y += 40;
      return { x, y };
    },
  }));

  useEffect(() => {
    if (!notice) return;
    const t = setTimeout(() => setNotice(null), 2600);
    return () => clearTimeout(t);
  }, [notice]);

  const toPlane = (clientX: number, clientY: number) => {
    const r = plane.current!.getBoundingClientRect();
    return { x: clientX - r.left, y: clientY - r.top };
  };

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
      moved = true;
      setPending((cur) => (cur ? { ...cur, ...toPlane(ev.clientX, ev.clientY) } : cur));
    };
    const up = (ev: PointerEvent) => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
      if (!moved) return; // a tap: wait for a tap on an input
      const el = document.elementFromPoint(ev.clientX, ev.clientY)?.closest<HTMLElement>("[data-in-node]");
      setPending(null);
      if (el) tryConnect(from, { node: el.dataset.inNode!, port: el.dataset.inPort! });
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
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
    const start = { x: e.clientX, y: e.clientY, nx: node.x, ny: node.y };
    let moved = false;
    const move = (ev: PointerEvent) => {
      const dx = ev.clientX - start.x;
      const dy = ev.clientY - start.y;
      if (Math.abs(dx) + Math.abs(dy) > 3) moved = true;
      if (moved) moveNode(node.id, Math.max(0, Math.min(PLANE.width - NODE_W, start.nx + dx)), Math.max(0, Math.min(PLANE.height - 80, start.ny + dy)));
    };
    const up = () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
      if (!moved) select(node.id);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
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
    if (b.x < a.x + 40) {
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
      onPointerDown={(e) => {
        if (e.target === e.currentTarget || e.target === plane.current || (e.target as Element).classList.contains("wf-wires")) {
          select(null);
          setWireOn(null);
          setPending(null);
        }
      }}
    >
      <div className="wf-plane" ref={plane} style={{ width: PLANE.width, height: PLANE.height }}>
        <svg className="wf-wires" width={PLANE.width} height={PLANE.height}>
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
              <button className="icon-btn sm wf-unwire" style={{ left: (a.x + b.x) / 2 - 13, top: (b.x < a.x + 40 ? Math.max(a.y, b.y) + 70 : (a.y + b.y) / 2) - 13 }} aria-label="Remove this wire" title="Remove this wire" onClick={() => { disconnect(w.id); setWireOn(null); }}>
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
              className={`wf-node ${selected === node.id ? "selected" : ""} ${r?.error ? "broken" : ""}`}
              style={{ left: node.x, top: node.y, width: NODE_W, "--cat": color } as React.CSSProperties}
            >
              <header className="wf-node-head" onPointerDown={(e) => startMove(e, node)}>
                <i className="wf-node-dot" />
                <b>{s?.label ?? "Missing component"}</b>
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
      {notice && <div className="wf-notice">{notice}</div>}
      {pending && <div className="wf-notice soft">Now tap an input that lights up.</div>}
    </div>
  );
});
