import { useEffect, useRef, useState } from "react";
import { Blocks, GripVertical, LayoutTemplate, Pause, Play, Plus, TrendingDown, X } from "lucide-react";
import { useCompact } from "../../ui/responsive";
import { formatNumber } from "../../ui/controls";
import { BUILTINS } from "../../workflow/builtins";
import { CATEGORIES, type Category } from "../../workflow/sdk";
import { Canvas, CATEGORY_COLORS, type CanvasHandle } from "./Canvas";
import { Inspector, Overview } from "./Inspector";
import { RunPanel } from "./RunPanel";
import { shapeOf, startLab, useLab } from "./store";
import "./lab.css";

/*
 * The Lab: build an AI as a workflow of components — examples, tokenizer, embedding,
 * transformer, neural network, a goal or a game world — wire them up, then train the whole
 * thing by gradient descent or neuroevolution. Every component is code you can read, copy and
 * change, and you can write new ones.
 *
 * On a phone the canvas fills the screen; the component list, the selected component's
 * settings, training and templates slide up over it.
 */

let started = false;

type Sheet = "add" | "train" | "start" | null;

/** A component being dragged out of the list. */
interface Dragging {
  type: string;
  label: string;
  x: number;
  y: number;
}

export default function Lab() {
  const compact = useCompact();
  const canvas = useRef<CanvasHandle>(null);
  const [dragging, setDragging] = useState<Dragging | null>(null);
  const [sheet, setSheet] = useState<Sheet>(null);
  const selected = useLab((s) => s.selected);
  useEffect(() => {
    if (!started) {
      started = true;
      void startLab();
    }
    return () => {
      useLab.getState().pause();
      useLab.getState().stopSharing();
    };
  }, []);
  // Tapping a component opens its settings in place of any other sheet.
  // On a phone, the component then moves up above its sheet.
  useEffect(() => {
    if (!selected) return;
    setSheet(null);
    if (compact) requestAnimationFrame(() => canvas.current?.reveal(selected, 0.36));
  }, [selected, compact]);

  const add = (type: string, at = canvas.current?.center() ?? { x: 60, y: 60 }) => {
    useLab.getState().addNode(type, at.x, at.y);
  };
  const drop = (type: string, clientX: number, clientY: number) => {
    const at = canvas.current?.dropAt(clientX, clientY);
    if (at) add(type, at);
  };
  const palette = <Palette onAdd={(t) => add(t)} onDrag={setDragging} onDrop={drop} />;
  const ghost = dragging && (
    <div className="wf-drag-ghost" style={{ left: dragging.x, top: dragging.y, "--cat": CATEGORY_COLORS[shapeOf(dragging.type, useLab.getState().shapes)?.category ?? "custom"] } as React.CSSProperties}>
      <i />
      {dragging.label}
    </div>
  );

  if (compact) {
    const open = selected && !sheet ? "node" : sheet;
    const close = () => (open === "node" ? useLab.getState().select(null) : setSheet(null));
    const toggle = (id: Exclude<Sheet, null>) => {
      useLab.getState().select(null);
      setSheet(sheet === id ? null : id);
    };
    return (
      <div className={`wf-phone ${dragging ? "dragging" : ""}`}>
        <div className="wf-phone-bar">
          <Toolbar />
          <button className={`icon-btn ${open === "start" ? "active" : ""}`} aria-label="Start from a template" title="Start from a template" onClick={() => toggle("start")}>
            <LayoutTemplate size={17} />
          </button>
          <button className={`icon-btn ${open === "train" ? "active" : ""}`} aria-label="Training" title="Training" onClick={() => toggle("train")}>
            <TrendingDown size={17} />
          </button>
        </div>
        <div className="wf-phone-stage">
          <Canvas ref={canvas} />
          {!open && (
            <button className="btn primary wf-fab" onClick={() => toggle("add")}>
              <Plus size={17} />
              Add
            </button>
          )}
          {open && (
            <section className={`wf-sheet ${open}`} aria-label={open === "node" ? "Component settings" : open === "add" ? "Add a component" : open === "train" ? "Training" : "Start from"}>
              <button className="icon-btn sm wf-sheet-close" aria-label="Close" onClick={close}>
                <X size={16} />
              </button>
              <div className="wf-sheet-body">{open === "node" ? <Inspector /> : open === "add" ? palette : open === "train" ? <RunPanel /> : <Overview />}</div>
            </section>
          )}
        </div>
        {ghost}
      </div>
    );
  }

  return (
    <div className={`wf-page ${dragging ? "dragging" : ""}`}>
      <aside className="panel wf-palette-panel">{palette}</aside>
      <section className="wf-center">
        <div className="panel wf-canvas-panel">
          <Canvas ref={canvas} />
        </div>
        <div className="panel wf-run-panel">
          <RunPanel />
        </div>
      </section>
      <aside className="panel wf-side">
        <Inspector />
      </aside>
      {ghost}
    </div>
  );
}

function Toolbar() {
  const { report, training, method, building } = useLab();
  const sharing = useLab((x) => x.live.sharing);
  const s = useLab.getState();
  const ready = !!report?.methods.includes(method) && !(method === "evolution" && report?.live && !sharing);
  return (
    <div className="wf-toolbar">
      <button className={`btn ${training ? "" : "primary"}`} onClick={training ? s.pause : s.train} disabled={!ready || building}>
        {training ? <Pause size={15} /> : <Play size={15} fill="currentColor" />}
        {training ? "Pause" : "Train"}
      </button>
      <span className="muted">{report ? `${formatNumber(report.weights)} weights` : "Building…"}</span>
    </div>
  );
}

/**
 * Every component you can add: the built-in ones by kind, then yours. Tap one to add it in the
 * middle of the view, or drag it onto the canvas (on a touch screen, drag it sideways or by its
 * grip, or hold it first).
 */
function Palette({ onAdd, onDrag, onDrop }: { onAdd: (type: string) => void; onDrag: (d: Dragging | null) => void; onDrop: (type: string, x: number, y: number) => void }) {
  const { shapes, flow } = useLab();
  const dragged = useRef(false);
  const groups = new Map<Category, { type: string; label: string; summary: string }[]>();
  for (const [type, b] of Object.entries(BUILTINS)) {
    const list = groups.get(b.module.category) ?? [];
    list.push({ type, label: b.module.label, summary: b.module.summary });
    groups.set(b.module.category, list);
  }
  const mine = flow.custom.map((c) => ({ type: `custom:${c.id}`, label: shapes[`custom:${c.id}`]?.label ?? "Your component", summary: shapes[`custom:${c.id}`]?.summary ?? "" }));

  const press = (e: React.PointerEvent, type: string, label: string) => {
    if (e.button !== 0) return;
    dragged.current = false;
    const start = { x: e.clientX, y: e.clientY };
    const onGrip = !!(e.target as Element).closest(".wf-grip");
    let active = false;
    // A finger that rests on an item picks it up; one that moves first scrolls the list.
    const hold = e.pointerType === "mouse" ? 0 : window.setTimeout(() => begin(start.x, start.y), 320);
    const begin = (x: number, y: number) => {
      active = true;
      dragged.current = true;
      navigator.vibrate?.(8);
      onDrag({ type, label, x, y });
    };
    // Once dragging, stop the list from scrolling under the finger.
    const blockScroll = (ev: TouchEvent) => active && ev.preventDefault();
    const move = (ev: PointerEvent) => {
      if (ev.pointerId !== e.pointerId) return;
      const dx = ev.clientX - start.x;
      const dy = ev.clientY - start.y;
      if (!active) {
        const far = Math.hypot(dx, dy) > 6;
        if (far) clearTimeout(hold);
        if (far && (e.pointerType === "mouse" || onGrip || Math.abs(dx) > Math.abs(dy))) begin(ev.clientX, ev.clientY);
        return;
      }
      onDrag({ type, label, x: ev.clientX, y: ev.clientY });
    };
    const up = (ev: PointerEvent) => {
      if (ev.pointerId !== e.pointerId) return;
      clearTimeout(hold);
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
      window.removeEventListener("pointercancel", up);
      window.removeEventListener("touchmove", blockScroll);
      if (!active) return;
      onDrag(null);
      if (ev.type === "pointerup") onDrop(type, ev.clientX, ev.clientY);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
    window.addEventListener("pointercancel", up);
    window.addEventListener("touchmove", blockScroll, { passive: false });
  };

  return (
    <nav className="wf-palette" aria-label="Components">
      <div className="wf-palette-head">
        <Blocks size={14} />
        <b>Components</b>
      </div>
      {(Object.keys(CATEGORIES) as Category[]).map((cat) => {
        const list = cat === "custom" ? mine : (groups.get(cat) ?? []);
        if (cat !== "custom" && !list.length) return null;
        return (
          <section key={cat} className="wf-palette-group" style={{ "--cat": CATEGORY_COLORS[cat] } as React.CSSProperties}>
            <small>{CATEGORIES[cat]}</small>
            {list.map((c) => (
              <button
                key={c.type}
                className="wf-palette-item"
                onPointerDown={(e) => press(e, c.type, c.label)}
                onContextMenu={(e) => e.preventDefault()}
                onClick={() => {
                  if (!dragged.current) onAdd(c.type);
                  dragged.current = false;
                }}
                title={c.summary}
              >
                <GripVertical size={13} className="wf-grip" />
                <i />
                {c.label}
                <Plus size={13} />
              </button>
            ))}
            {cat === "custom" && (
              <button
                className="btn ghost sm wf-new-component"
                onClick={async () => {
                  const type = await useLab.getState().newComponent();
                  onAdd(type);
                }}
              >
                <Plus size={13} />
                Write a new component
              </button>
            )}
          </section>
        );
      })}
    </nav>
  );
}
