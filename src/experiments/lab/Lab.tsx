import { useEffect, useRef } from "react";
import { Blocks, Pause, Play, Plus, Settings2, TrendingDown, Workflow as WorkflowIcon } from "lucide-react";
import { CompactPage, openCompactSection, useCompact } from "../../ui/responsive";
import { formatNumber } from "../../ui/controls";
import { BUILTINS } from "../../workflow/builtins";
import { CATEGORIES, type Category } from "../../workflow/sdk";
import { Canvas, CATEGORY_COLORS, type CanvasHandle } from "./Canvas";
import { Inspector } from "./Inspector";
import { RunPanel } from "./RunPanel";
import { startLab, useLab } from "./store";
import "./lab.css";

/*
 * The Lab: build an AI as a workflow of components — examples, tokenizer, embedding,
 * transformer, neural network, a goal or a game world — wire them up, then train the whole
 * thing by gradient descent or neuroevolution. Every component is code you can read, copy and
 * change, and you can write new ones.
 */

let started = false;

export default function Lab() {
  const compact = useCompact();
  const canvas = useRef<CanvasHandle>(null);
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

  const add = (type: string) => {
    const at = canvas.current?.center() ?? { x: 60, y: 60 };
    useLab.getState().addNode(type, at.x, at.y);
    if (compact) openCompactSection("workflow", "canvas");
  };

  if (compact) {
    return (
      <CompactPage
        page="workflow"
        className="wf-compact"
        toolbar={<Toolbar />}
        sections={[
          { id: "canvas", label: "Workflow", icon: WorkflowIcon, render: () => <Canvas ref={canvas} /> },
          { id: "component", label: "Component", icon: Settings2, scroll: true, render: () => <Inspector /> },
          { id: "train", label: "Train", icon: TrendingDown, scroll: true, render: () => <RunPanel /> },
          { id: "add", label: "Add", icon: Plus, scroll: true, render: () => <Palette onAdd={add} /> },
        ]}
      />
    );
  }

  return (
    <div className="wf-page">
      <aside className="panel wf-palette-panel">
        <Palette onAdd={add} />
      </aside>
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

/** Every component you can add: the built-in ones by kind, then yours. */
function Palette({ onAdd }: { onAdd: (type: string) => void }) {
  const { shapes, flow } = useLab();
  const groups = new Map<Category, { type: string; label: string; summary: string }[]>();
  for (const [type, b] of Object.entries(BUILTINS)) {
    const list = groups.get(b.module.category) ?? [];
    list.push({ type, label: b.module.label, summary: b.module.summary });
    groups.set(b.module.category, list);
  }
  const mine = flow.custom.map((c) => ({ type: `custom:${c.id}`, label: shapes[`custom:${c.id}`]?.label ?? "Your component", summary: shapes[`custom:${c.id}`]?.summary ?? "" }));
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
              <button key={c.type} className="wf-palette-item" onClick={() => onAdd(c.type)} title={c.summary}>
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
